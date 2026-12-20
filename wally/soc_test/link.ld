OUTPUT_ARCH("riscv")
ENTRY(_start)
SECTIONS
{
  . = 0x80000000;
  .text : { *(.text.init) *(.text*) }
  . = ALIGN(64);
  .rodata : { *(.rodata*) *(.srodata*) }
  . = ALIGN(64);
  .data : { *(.data*) *(.sdata*) }
  . = ALIGN(64);
  .bss : { *(.bss*) *(.sbss*) *(COMMON) }
  . = ALIGN(16);
  . = . + 0x10000;
  _stack_top = .;
}
