// Q2 pack layout: weights, scales, 12 bytes of global scales and alignment padding.
// Never publish partial data. On failure the caller overwrites both destinations
// from a full scratch-buffer read, or reports an I/O error.
#include <sys/uio.h>
#include <stdint.h>
#include <unistd.h>
#ifdef __ANDROID__
#include <dlfcn.h>
typedef ssize_t (*ReadVectors)(int,const struct iovec *,int,off_t);
static _Thread_local ReadVectors reader;
static _Thread_local int tried;
#endif
int lf_read_q2(int fd, uint64_t off, void *w, size_t nw, void *s, size_t ns,
               void *tail, size_t nt) {
    if (fd < 0 || !nw || !ns || nt < 12) return 0;
    struct iovec parts[3] = {{w,nw},{s,ns},{tail,nt}};
#ifdef __ANDROID__
    if (!tried) {
        reader = (ReadVectors)dlsym(RTLD_DEFAULT,"preadv");
        tried = 1;
    }
    if (!reader) return 0;
    return reader(fd,parts,3,(off_t)off)==(ssize_t)(nw+ns+nt);
#else
    return preadv(fd,parts,3,(off_t)off)==(ssize_t)(nw+ns+nt);
#endif
}
