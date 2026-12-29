/* Read only the valid score prefix. Subtract its maximum, approximate exponentials
 * with the table and normalize to probability codes. The selected weighted-V path
 * reads these codes, not the floating diagnostic. */

#ifndef RUNQ_SOFTMAX_INTEGER_H
#define RUNQ_SOFTMAX_INTEGER_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <inttypes.h>

typedef unsigned __int128 SoftWide;
#define SOFT_EXP_F 30
#define SOFT_WEIGHT_F 30
#define SOFT_RECIP_F 31
#define SOFT_RECIP_INDEX 10
#define SOFT_CONTEXT 8192

typedef struct {
  uint64_t sum, normalized, seed, mr, correction, refined_product, reciprocal;
  int exponent, reciprocal_index;
} SoftReciprocal;

typedef struct {
  uint64_t address, offset, left, right, difference, product, correction, code;
  int tail;
} SoftExpLookup;

static uint64_t soft_round(SoftWide value, int shift) {
  if (shift < 0) return (uint64_t)(value << -shift);
  if (!shift) return (uint64_t)value;
  return (uint64_t)((value + ((SoftWide)1 << (shift-1))) >> shift);
}

/* Preserve the low input bits as the within-cell position. */
static SoftExpLookup soft_exp_lookup(uint64_t gap, int fraction, int grid_bits,
                                    const uint32_t *table, uint64_t entries) {
  SoftExpLookup e = {0};
  if (fraction <= grid_bits || fraction > 30 || entries < 2) abort();
  int shift = fraction - grid_bits;
  uint64_t step = UINT64_C(1) << shift;
  e.address = gap >> shift;
  e.offset = gap & (step - 1);
  if (gap > (entries - 1) * step) { e.tail = 1; return e; }
  e.left = table[e.address];
  e.right = e.address + 1 < entries ? table[e.address + 1] : e.left;
  if (e.right > e.left) abort();
  e.difference = e.left - e.right;
  e.product = e.difference * e.offset;
  e.correction = soft_round(e.product, shift);
  e.code = e.left - e.correction;
  return e;
}

/* Normalize the integer denominator once; one Newton step refines the LUT seed. */
static SoftReciprocal soft_reciprocal(uint64_t sum, const uint32_t *table) {
  SoftReciprocal r = {0};
  if (!sum) { fprintf(stderr,"Zero softmax denominator\n"); exit(2); }
  r.sum = sum; r.exponent = 63 - __builtin_clzll(sum);
  r.normalized = r.exponent > 31 ? sum >> (r.exponent-31) : sum << (31-r.exponent);
  r.reciprocal_index = (int)((r.normalized - (UINT64_C(1)<<31)) >> (31-SOFT_RECIP_INDEX));
  r.seed = table[r.reciprocal_index];
  r.mr = soft_round((SoftWide)r.normalized*r.seed,31);
  r.correction = (UINT64_C(1)<<32)-r.mr;
  r.refined_product = r.seed*r.correction;
  r.reciprocal = soft_round((SoftWide)r.seed*r.correction,31);
  return r;
}

#ifndef SOFTMAX_INTEGER_KERNEL_ONLY
typedef struct {
  uint64_t rows, count, tail, exp_zero, outside, sum_min, sum_max, delta_max_code;
  uint64_t norm_max, seed_max, mr_product_max, correction_max, refine_product_max, reciprocal_max, weight_product_max;
  uint64_t interpolation_offset_max, interpolation_difference_max, interpolation_product_max;
  uint64_t error_bins[32], shift_bins[65];
  double gap_max, error_sum, error_max, row_l1_max, row_sum_error_max;
  int max_pos, max_index;
  float max_reference, max_candidate;
} SoftStats;
typedef struct {
  int present, pos, fraction, size;
  int32_t scores[3]; uint64_t delta[3], address[3], exp_code[3], weight[3];
  SoftExpLookup lookup[3];
  float reference[3], output[3], reference_exp[3], reference_sum;
  SoftReciprocal reciprocal;
} SoftExample;

static int soft_grid_bits;
static uint32_t *soft_exp_table, soft_recip_table[1<<SOFT_RECIP_INDEX];
static uint64_t soft_entries;
static const char *soft_output;
static SoftStats soft_stats[28][24];
static SoftExample soft_examples[28];

static void soft_apply(float *out, int size, int layer, int head) {
  if (!softmax_integer_enabled && !soft_output) { softmax(out,size); return; }
  if (size<1 || size>SOFT_CONTEXT) { fprintf(stderr,"Softmax context outside contract\n"); exit(2); }
  SoftStats *s = &soft_stats[layer][head];
  const int32_t *codes = softmax_score_codes[head];
  int f = attention_formats[layer].score_fraction;
  int32_t maximum = codes[0];
  for (int i=1;i<size;i++) if (codes[i]>maximum) maximum=codes[i];
  float reference[SOFT_CONTEXT], ref_exp[3]={0}, ref_sum=0;
  if (soft_output) {
    for(int i=0;i<size;i++) reference[i]=ldexpf((float)codes[i],-f);
    if(head==0 && size==3) {
      float mx=reference[0]; for(int i=1;i<size;i++) if(reference[i]>mx) mx=reference[i];
      for(int i=0;i<size;i++){ref_exp[i]=expf(reference[i]-mx);ref_sum+=ref_exp[i];}
    }
    softmax(reference,size);
  }
  uint64_t exp_codes[SOFT_CONTEXT], sum=0;
  SoftExpLookup lookups[3] = {0};
  for(int i=0;i<size;i++) {
    uint64_t delta=(uint64_t)((int64_t)maximum-(int64_t)codes[i]);
    if(soft_output) {
      double gap=ldexp((double)delta,-f);
      if(gap>s->gap_max)s->gap_max=gap;
      if(delta>s->delta_max_code)s->delta_max_code=delta;
      s->shift_bins[gap>=64?64:(int)gap]++;
    }
    if(!softmax_integer_enabled) continue;
    SoftExpLookup lookup=soft_exp_lookup(delta,f,soft_grid_bits,soft_exp_table,soft_entries);
    exp_codes[i]=lookup.code;
    if(head==0 && size==3)lookups[i]=lookup;
    if(soft_output){
      s->tail+=lookup.tail;s->exp_zero+=!exp_codes[i];
      if(lookup.offset>s->interpolation_offset_max)s->interpolation_offset_max=lookup.offset;
      if(lookup.difference>s->interpolation_difference_max)s->interpolation_difference_max=lookup.difference;
      if(lookup.product>s->interpolation_product_max)s->interpolation_product_max=lookup.product;
    }
    sum+=exp_codes[i];
  }
  if(!softmax_integer_enabled) {
    if(soft_output){s->rows++;s->count+=size;}
    softmax(out,size); return;
  }
  SoftReciprocal r=soft_reciprocal(sum,soft_recip_table);
  if(sum>(UINT64_C(1)<<42) || r.normalized>UINT32_MAX || r.reciprocal>(UINT64_C(1)<<31)) {
    fprintf(stderr,"Softmax intermediate exceeds proved bound\n");exit(2);
  }
  double l1=0, output_sum=0;
  for(int i=0;i<size;i++) {
    uint64_t product=exp_codes[i]*r.reciprocal;
    uint64_t weight=soft_round(product,r.exponent+31-SOFT_WEIGHT_F);
    if(weight>(UINT64_C(1)<<30)){s->outside++;weight=UINT64_C(1)<<30;}
    weighted_v_weight_codes[head][i]=(uint32_t)weight;
    out[i]=ldexpf((float)weight,-SOFT_WEIGHT_F);
    if(soft_output) {
      double error=fabs((double)out[i]-reference[i]); l1+=error;output_sum+=out[i];s->error_sum+=error;
      int bin=error?((int)floor(log2(error))+30):0;if(bin<0)bin=0;if(bin>31)bin=31;s->error_bins[bin]++;
      if(error>s->error_max){s->error_max=error;s->max_pos=size-1;s->max_index=i;s->max_reference=reference[i];s->max_candidate=out[i];}
      if(product>s->weight_product_max)s->weight_product_max=product;
      if(head==0 && size==3) {
        SoftExample *e=&soft_examples[layer];e->present=1;e->pos=size-1;e->fraction=f;e->size=size;e->reciprocal=r;
        e->scores[i]=codes[i];e->delta[i]=(uint64_t)((int64_t)maximum-codes[i]);e->address[i]=lookups[i].address;e->lookup[i]=lookups[i];
        e->exp_code[i]=exp_codes[i];e->weight[i]=weight;e->reference[i]=reference[i];e->output[i]=out[i];
        e->reference_exp[i]=ref_exp[i];e->reference_sum=ref_sum;
      }
    }
  }
  if(soft_output) {
    if(!s->rows || sum<s->sum_min)s->sum_min=sum;
    if(sum>s->sum_max)s->sum_max=sum;
    if(l1>s->row_l1_max)s->row_l1_max=l1;
    if(fabs(output_sum-1)>s->row_sum_error_max)s->row_sum_error_max=fabs(output_sum-1);
    #define SOFT_MAX(field,value) if((value)>s->field)s->field=(value)
    SOFT_MAX(norm_max,r.normalized);SOFT_MAX(seed_max,r.seed);SOFT_MAX(mr_product_max,r.normalized*r.seed);
    SOFT_MAX(correction_max,r.correction);SOFT_MAX(refine_product_max,r.refined_product);
    SOFT_MAX(reciprocal_max,r.reciprocal);
    #undef SOFT_MAX
    s->rows++;s->count+=size;
  }
}

static void soft_write(void) {
  FILE *fp=fopen(soft_output,"w");if(!fp){perror(soft_output);exit(2);}
  fprintf(fp,"{\"grid_bits\":%d,\"rows\":[",soft_grid_bits);
  for(int l=0;l<28;l++)for(int h=0;h<24;h++) {
    SoftStats *s=&soft_stats[l][h];
    fprintf(fp,"%s{\"layer\":%d,\"head\":%d",l||h?",":"",l,h);
    #define SOFT_JSON_INT(x) fprintf(fp,",\""#x"\":%" PRIu64,s->x)
    SOFT_JSON_INT(rows);SOFT_JSON_INT(count);SOFT_JSON_INT(tail);SOFT_JSON_INT(exp_zero);SOFT_JSON_INT(outside);
    SOFT_JSON_INT(sum_min);SOFT_JSON_INT(sum_max);SOFT_JSON_INT(delta_max_code);SOFT_JSON_INT(norm_max);
    SOFT_JSON_INT(seed_max);SOFT_JSON_INT(mr_product_max);SOFT_JSON_INT(correction_max);SOFT_JSON_INT(refine_product_max);
    SOFT_JSON_INT(reciprocal_max);SOFT_JSON_INT(weight_product_max);
    SOFT_JSON_INT(interpolation_offset_max);SOFT_JSON_INT(interpolation_difference_max);SOFT_JSON_INT(interpolation_product_max);
    #undef SOFT_JSON_INT
    #define SOFT_JSON_FLOAT(x) fprintf(fp,",\""#x"\":%.17g",s->x)
    SOFT_JSON_FLOAT(gap_max);SOFT_JSON_FLOAT(error_sum);SOFT_JSON_FLOAT(error_max);SOFT_JSON_FLOAT(row_l1_max);SOFT_JSON_FLOAT(row_sum_error_max);
    #undef SOFT_JSON_FLOAT
    fprintf(fp,",\"maximum\":{\"pos\":%d,\"index\":%d,\"reference\":%.17g,\"candidate\":%.17g},\"error_bins\":[",s->max_pos,s->max_index,s->max_reference,s->max_candidate);
    for(int j=0;j<32;j++)fprintf(fp,"%s%" PRIu64,j?",":"",s->error_bins[j]);
    fputs("],\"shift_bins\":[",fp);for(int j=0;j<65;j++)fprintf(fp,"%s%" PRIu64,j?",":"",s->shift_bins[j]);fputs("]}",fp);
  }
  fputs("],\"examples\":[",fp);
  for(int l=0;l<28;l++) {
    SoftExample *e=&soft_examples[l];SoftReciprocal *r=&e->reciprocal;
    fprintf(fp,"%s{\"layer\":%d,\"present\":%d,\"pos\":%d,\"fraction\":%d,\"reference_sum\":%.17g,\"reciprocal\":{",l?",":"",l,e->present,e->pos,e->fraction,e->reference_sum);
    fprintf(fp,"\"sum\":%" PRIu64 ",\"exponent\":%d,\"index\":%d",r->sum,r->exponent,r->reciprocal_index);
    #define SOFT_R(x) fprintf(fp,",\""#x"\":%" PRIu64,r->x)
    SOFT_R(normalized);SOFT_R(seed);SOFT_R(mr);SOFT_R(correction);SOFT_R(refined_product);SOFT_R(reciprocal);
    #undef SOFT_R
    fputs("},\"terms\":[",fp);
    for(int i=0;i<e->size;i++) {
      SoftExpLookup *v=&e->lookup[i];
      fprintf(fp,"%s{\"index\":%d,\"score_code\":%d,\"delta\":%" PRIu64 ",\"address\":%" PRIu64 ",\"exp_code\":%" PRIu64 ",\"weight_code\":%" PRIu64 ",\"reference_exp\":%.17g,\"reference\":%.17g,\"output\":%.17g",i?",":"",i,e->scores[i],e->delta[i],e->address[i],e->exp_code[i],e->weight[i],e->reference_exp[i],e->reference[i],e->output[i]);
      fprintf(fp,",\"offset\":%" PRIu64 ",\"left\":%" PRIu64 ",\"right\":%" PRIu64 ",\"difference\":%" PRIu64 ",\"interpolation_product\":%" PRIu64 ",\"interpolation_correction\":%" PRIu64 "}",v->offset,v->left,v->right,v->difference,v->product,v->correction);
    }
    fputs("]}",fp);
  }
  fputs("]}\n",fp);if(fclose(fp))exit(2);
}

static void soft_prepare(void) {
  const char *bits=getenv("RUNQ_SOFTMAX_INTEGER_BITS");soft_grid_bits=bits?atoi(bits):0;
  softmax_integer_enabled=soft_grid_bits!=0;soft_output=getenv("RUNQ_SOFTMAX_INTEGER_OUTPUT");
  if(softmax_integer_enabled) {
    if(soft_grid_bits!=8 && soft_grid_bits!=10 && soft_grid_bits!=12 && soft_grid_bits!=14)exit(2);
    const char *path=getenv("RUNQ_SOFTMAX_INTEGER_TABLE");FILE *fp=path?fopen(path,"rb"):NULL;if(!fp)exit(2);
    uint32_t header[2];if(fread(header,4,2,fp)!=2 || header[0]!=(uint32_t)soft_grid_bits)exit(2);
    soft_entries=header[1];if(soft_entries<2 || soft_entries>4000000)exit(2);
    soft_exp_table=calloc(soft_entries,4);if(!soft_exp_table)exit(2);
    if(fread(soft_exp_table,4,soft_entries,fp)!=soft_entries || fread(soft_recip_table,4,1024,fp)!=1024)exit(2);
    if(fgetc(fp)!=EOF || fclose(fp) || soft_exp_table[0]!=(UINT32_C(1)<<30))exit(2);
  }
  if(soft_output)atexit(soft_write);
}
#endif
#endif
