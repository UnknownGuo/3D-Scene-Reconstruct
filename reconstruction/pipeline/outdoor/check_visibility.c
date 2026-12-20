/* Stream a native COLMAP points-visibility sidecar. Indices are workspace indices. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <inttypes.h>
#include <string.h>

static int check(FILE *fp, uint64_t n, uint32_t width) {
    uint64_t raw=0, total=0;
    if(fread(&raw,8,1,fp)!=1 || raw!=n || width==0 || width>1000000) return 3;
    uint64_t *hist=calloc(width+1,sizeof(uint64_t));
    uint64_t *frames=calloc(width,sizeof(uint64_t));
    uint64_t *last=calloc(width,sizeof(uint64_t));
    uint32_t *row=calloc(width,sizeof(uint32_t));
    if(!hist||!frames||!last||!row) return 4;
    for(uint64_t i=1;i<=n;++i){
        uint32_t k=0;
        if(fread(&k,4,1,fp)!=1 || k>width || !k || fread(row,4,k,fp)!=k) return 5;
        ++hist[k];
        total+=k;
        for(uint32_t j=0;j<k;++j){
            uint32_t q=row[j];
            if(q>=width || last[q]==i) return 6;
            last[q]=i;
            ++frames[q];
        }
    }
    if(fgetc(fp)!=EOF || ferror(fp)) return 7;
    printf("{\"points\":%"PRIu64",\"links\":%"PRIu64",\"support\":[",n,total);
    for(uint32_t i=0;i<=width;++i) printf("%s%"PRIu64,i?",":"",hist[i]);
    printf("],\"per_frame\":[");
    for(uint32_t i=0;i<width;++i) printf("%s%"PRIu64,i?",":"",frames[i]);
    puts("]}");
    free(hist);free(frames);free(last);free(row);
    return 0;
}
int main(int argc,char **argv) {
    if(argc!=4) return 2;
    const uint32_t one=1;
    if(*(const unsigned char*)&one!=1) return 2;
    FILE *f=fopen(argv[1],"rb");
    if(!f) return 1;
    int r=check(f,strtoull(argv[2],NULL,10),(uint32_t)strtoul(argv[3],NULL,10));
    fclose(f);
    return r;
}
