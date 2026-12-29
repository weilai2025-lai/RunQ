/* Collect per-operator extrema on the host. These reports may be omitted in hardware;
 * the range checks in the selected arithmetic are a different responsibility. */

#ifndef RUNQ28_ACCEL_RANGES_H
#define RUNQ28_ACCEL_RANGES_H

/* These range-only records remain available when the optional F18/W20 error
 * references are omitted. All formats still execute their original quantizer
 * and clipping checks. Missing error diagnostics are not reported as zero. */
static void accel_ranges_report(void) {
    const char *path=getenv("RUNQ_ACCEL_RANGES");
    if(!path)return;
    FILE *f=fopen(path,"w");if(!f)abort();
    fputs("{\"f18\":[",f);
    for(int l=0;l<28;l++)for(int p=0;p<2;p++){
        F18Stats *s=&f18_stats[l][p];
        fprintf(f,"%s{\"layer\":%d,\"projection\":%d,\"n\":%llu,\"low\":\"%lld\",\"high\":\"%lld\",\"clips\":[",
            l||p?",":"",l,p,(unsigned long long)s->n,(long long)s->low,(long long)s->high);
        for(int k=0;k<3;k++)fprintf(f,"%s%llu",k?",":"",(unsigned long long)s->clips[k]);
        fputs("]}",f);
    }
    fputs("],\"w20\":[",f);
    for(int l=0;l<28;l++){
        W20Stats *s=&w20_stats[l];
        fprintf(f,"%s{\"layer\":%d,\"n\":%llu,\"input_max\":%.17g,\"group_max\":\"%lld\",\"clips\":[",
            l?",":"",l,(unsigned long long)s->n,s->input_max,(long long)s->group_max);
        for(int k=0;k<9;k++)fprintf(f,"%s%llu",k?",":"",(unsigned long long)s->clips[k]);
        fputs("]}",f);
    }
    fputs("]}\n",f);if(fclose(f))abort();
}
static void accel_ranges_register(void) {
    static int ready;
    if(!ready){ready=1;atexit(accel_ranges_report);}
}
#endif
