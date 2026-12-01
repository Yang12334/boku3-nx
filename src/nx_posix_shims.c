#if defined(__SWITCH__)

#include <errno.h>
#include <malloc.h>
#include <stddef.h>
#include <time.h>
#include <unistd.h>

int posix_memalign(void** memptr, size_t alignment, size_t size)
{
    if (!memptr || alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0)
        return EINVAL;
    void* p = memalign(alignment, size ? size : 1);
    if (!p)
        return ENOMEM;
    *memptr = p;
    return 0;
}

int timespec_get(struct timespec* ts, int base)
{
    if (!ts || base != 1)
        return 0;
    return clock_gettime(CLOCK_REALTIME, ts) == 0 ? base : 0;
}

long sysconf(int name)
{
#ifdef _SC_NPROCESSORS_ONLN
    if (name == _SC_NPROCESSORS_ONLN)
        return 4;
#endif
    (void)name;
    return 4096;
}

int pipe(int fds[2])
{
    if (fds) {
        fds[0] = -1;
        fds[1] = -1;
    }
    errno = ENOSYS;
    return -1;
}

#endif /* __SWITCH__ */
