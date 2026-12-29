#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
struct j{void(*f)(void*);void*d;};
static int*busy(void){return dlsym(RTLD_DEFAULT,"fake_busy");}
static void*go(void*p){struct j*q=p;q->f(q->d);__atomic_fetch_sub(busy(),1,__ATOMIC_RELEASE);return 0;}
int cuLaunchHostFunc(void*s,void(*f)(void*),void*d){if((long)s!=1||!busy())return 999;struct j*q=malloc(sizeof*q);q->f=f;q->d=d;__atomic_fetch_add(busy(),1,__ATOMIC_RELEASE);pthread_t t;return pthread_create(&t,0,go,q);}
