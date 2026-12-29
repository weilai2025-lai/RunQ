/* At layer 0 use the embedding planes. At later layers validate the producer, then
 * align the previous hidden code separately for RMSNorm and the residual bypass. */

#ifndef RUNQ_INTERLAYER23_PATH_H
#define RUNQ_INTERLAYER23_PATH_H
static void i23_enter(float*x,int l,int pos,int dim) {
  i23_prepare();r22_prepare();
  if(dim!=3072||r22_bits!=40||r22_mask!=3||TRACE.enabled||QKV_PROFILE.enabled)abort();
  i23_active=0;if(!l)return;
  if(i23_source_layer!=l-1||i23_source_pos!=pos||h17_active||emb_active)abort();
  RmsnormComputeQuantState*state=rmsnorm_computeq_state_for_block("att_rmsnorm_compute",0);
  if(!state||!state->enabled||state->scale_shift[l])abort();
  I23Stats*s=&i23_rows[l];s->fs=r22_rows[l-1][1].f;
  s->fr=fixedq_fractional_bits(state->input_step[l]);s->fx=res15_f[l];
  if(llround(ldexp(state->input_min[l],s->fr))!=-32768||llround(ldexp(state->input_max[l],s->fr))!=32767)abort();
  for(int j=0;j<dim;j++){
    int64_t code=i23_next[j];double value=ldexp((double)code,-s->fs);
    if(!s->n||value<s->low)s->low=value;if(!s->n||value>s->high)s->high=value;
    int64_t rr=i23_align(code,s->fs,s->fr),sr=i23_align(code,s->fs,s->fx);
    int64_t rc=i23_clip(rr,16,&s->rms_clips),sc=i23_clip(sr,40,&s->skip_clips);
    float old=ldexpf((float)code,-s->fs);uint64_t ignored=0;
    int64_t old_rms=fixedq_code_from_float(old,state->input_step[l],state->input_min[l],state->input_max[l]);
    int64_t old_skip=i23_clip(llround(ldexp((double)old,s->fx)),40,&ignored);
    s->rms_different+=rc!=old_rms;s->skip_different+=sc!=old_skip;
    double err=fabs(value-(double)old);if(err>s->float_max)s->float_max=err;
    err=fabs(ldexp((double)rc,-s->fr)-value);s->rms_error_sum+=err;if(err>s->rms_error_max)s->rms_error_max=err;
    err=fabs(ldexp((double)sc,-s->fx)-value);s->skip_error_sum+=err;if(err>s->skip_error_max)s->skip_error_max=err;
    i23_rms[j]=(int16_t)rc;i23_skip[j]=i23_skip_witness[j]=sc;
    if(!i23_mode&&x[j]!=old)abort();
    if(i23_mode&&!isnan(x[j]))abort();
    if(pos==2&&j==0){s->have=1;s->pos=pos;s->index=j;s->source=code;s->rms_raw=rr;s->rms=rc;s->skip_raw=sr;s->skip=sc;s->old_rms=old_rms;s->old_skip=old_skip;s->old_float=old;}
    if(i23_sample&&j%192==0)fprintf(i23_sample,"%d %d %d %"PRId64" %"PRId64" %"PRId64"\n",pos,l,j,code,i23_mode?rc:old_rms,i23_mode?sc:old_skip);
    s->n++;
  }i23_active=i23_mode;
}
#endif
