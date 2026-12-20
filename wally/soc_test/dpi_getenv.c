/* DPI function Wally's memory models import under Verilator (as cvw sim/verilator/wrapper.c) */
#include <stdlib.h>
#ifdef __cplusplus
extern "C"
#endif
const char *getenvval(const char *name) { const char *v = getenv(name); return v ? v : ""; }
