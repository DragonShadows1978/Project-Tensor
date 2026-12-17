import subprocess,sys
root=sys.argv[1]
old='for (unsigned j = (unsigned)lo + tid; j < (unsigned)hi; j += nt) {\n      float a = fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a;'
head='for (unsigned j = (unsigned)lo + tid; j < (unsigned)hi; j += nt) {'
for c in ['17c10062c','49831aee13c51f314ee59704ea715ae2df95c14b','859a408e7','29e7f2b28','b966fce66']:
    s=subprocess.run(['git','-C',root,'show',f'{c}:tensor_cuda/src/kernels.cu'],capture_output=True,text=True).stdout
    i=s.find(head)
    print(c[:9], 'full', s.count(old), 'head', s.count(head))
    if i>=0: print('   ', repr(s[i:i+200]))
