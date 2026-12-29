/* Declare the FFN output, residual and vocabulary operators after the attention types
 * they consume. */

#include "../ffn/w2_integer20.h"
#include "../residual/ffn_residual21.h"
#include "../residual/residual22.h"
#include "../residual/interlayer23_path.h"
#include "../output/final_rmsnorm25.h"
#include "../output/classifier26.h"
static double i23_h_value(int j,int layer){return ldexp((double)r22_h[j],-res15_f[layer]);}

