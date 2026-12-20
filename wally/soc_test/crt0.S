    .section .text.init
    .globl _start
_start:
    la   sp, _stack_top
    la   t0, _trap
    csrw mtvec, t0
    call main
1:  j    1b
    .align 4
_trap:                      /* any exception: report 0xBADF on the GPIO pins */
    li   t0, 0x10060000
    li   t1, -1
    sw   t1, 8(t0)
    li   t1, 0xBADF
    sw   t1, 12(t0)
2:  j    2b
