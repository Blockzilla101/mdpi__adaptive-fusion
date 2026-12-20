/* main.c - CORE-V Wally drives the fusion accelerator in its uncore.
 *
 *  1. read the accelerator's INFO register over the APB bridge (address decode + APB slot),
 *  2. the accelerator loads the model (weights, requant params, GELU and fusion tables) from
 *     system RAM as an AHB master (DMA LOAD),
 *  3. it writes the fusion table back to RAM over the AHB bus (DMA STORE) and the core checks it,
 *  4. per test case: the accelerator fetches the input windows from RAM, runs, and writes its
 *     64-byte result record into RAM; the core checks class, fusion weights, bypass and logits
 *     against the bit-exact model, and checks the PLIC sees interrupt source PLIC_ACC_ID (15).
 *
 * Reports on the GPIO pins: 0x600D pass, 0xBADn failure in step n.
 */
#include <stdint.h>
#include "acc_weights.h"
#include "acc_driver.h"
#include "soc_vectors.h"

#define GPIO_BASE   0x10060000u
#define PLIC_BASE   0x0C000000u
#define PLIC_ACC_ID 15

static void gpio(uint32_t v) {
  *(volatile uint32_t *)(GPIO_BASE + 0x08) = 0xFFFFFFFFu;   /* output_en  */
  *(volatile uint32_t *)(GPIO_BASE + 0x0C) = v;             /* output_val */
}
static void fail(int step) { gpio(0xBAD0u | (uint32_t)step); for (;;) ; }

/* D-cache maintenance (Zicbom, 64-byte lines): the accelerator writes RAM behind the cache. */
static inline void cbo_flush(volatile void *p) { __asm__ volatile("cbo.flush (%0)" :: "r"(p) : "memory"); }
static inline void cbo_inval(volatile void *p) { __asm__ volatile("cbo.inval (%0)" :: "r"(p) : "memory"); }

/* in .data so the loaded image initialises them (crt0 does not clear .bss) */
static volatile acc_result_t res __attribute__((aligned(64), section(".data"))) = {0};
static uint16_t plut_back[ACC_PLUT_IMG_WORDS] __attribute__((aligned(64), section(".data"))) = {1};

int main(void) {
  const uintptr_t A = ACC_BASE;
  gpio(1);

  /* 1. register access through the uncore APB bridge */
  uint32_t info = acc_rd(A, ACC_REG_INFO);
  if ((info & 0xF) != ACC_N_CLASSES) fail(1);

  /* 2. model images: accelerator = AHB master reading system RAM */
  if (acc_load_model_dma(A)) fail(2);

  /* 3. accelerator writes the fusion table back into RAM */
  for (uint32_t i = 0; i < ACC_PLUT_IMG_WORDS; i += 32) cbo_flush(&plut_back[i]);
  if (acc_dma(A, ACC_DMA_STORE, ACC_MEM_PLUT, 0, (uintptr_t)plut_back, ACC_PLUT_IMG_WORDS)) fail(3);
  for (uint32_t i = 0; i < ACC_PLUT_IMG_WORDS; i += 32) cbo_inval(&plut_back[i]);
  for (uint32_t i = 0; i < ACC_PLUT_IMG_WORDS; i++)
    if (plut_back[i] != acc_plut_img[i]) fail(3);

  /* 4. inferences with input fetch + result write-back over the AHB bus */
  for (int c = 0; c < SOC_N_CASES; c++) {
    const soc_case_t *t = &soc_cases[c];
    res.seq = 0;
    cbo_flush(&res);                       /* no dirty line may later overwrite the record */
    acc_wr(A, ACC_REG_Q_THRESH, t->th);
    acc_wr(A, ACC_REG_Q_SW, t->qword);
    int cls = acc_run_dma(A, t->in, &res, 0);
    cbo_inval(&res);                       /* read the record the accelerator wrote */
    if (res.seq != (uint32_t)(c + 1)) fail(4);
    if ((uint32_t)cls != t->cls || res.cls != t->cls) fail(5);
    if ((res.q_bypass & 0xFFFFFF) != t->qword || (res.q_bypass >> 24) != t->bypass) fail(6);
    for (int m = 0; m < 3; m++) if (res.w[m] != t->w[m]) fail(7);
    for (int k = 0; k < ACC_N_CLASSES; k++) if (res.logit[k] != t->logit[k]) fail(8);
    if (c == 0) {                          /* interrupt reached the PLIC as source 15 */
      uint32_t pend = *(volatile uint32_t *)(PLIC_BASE + 0x1000);
      if (!(pend & (1u << PLIC_ACC_ID))) fail(9);
    }
  }
  gpio(0x600D);
  for (;;) ;
}
