"""A6 foreground, sequential, bounded source builds; no GPU.
Prior art: DS1 nvcc incremental builds (Project-Tensor, 2026); GNU timeout;
RLIMIT_AS (POSIX). Taken: sm89/defines/optimization; ours: isolated seven arms.
"""
def mutation(arm):
    table={
          'MD1':('OUT,k_row_stride,v_row_stride,vi_row_stride,vs_row_stride','OUT,v_row_stride,k_row_stride,vi_row_stride,vs_row_stride'),
          'MD2':('vioff=(int64_t)bh*vi_row_stride+j*VD','vioff=(int64_t)bh*v_row_stride+j*VD'),
          'MD3':('tok=(int64_t)bh*vs_row_stride+j','tok=(int64_t)bh*(v_row_stride/VD)+j'),
          'MD4':('int capacity=(int)codes.shape[2];','int capacity=(int)k.shape[2];'),
          'MD5':('(int64_t)(row/N)*k_row_stride+(int64_t)j*D','(int64_t)(row/N)*(j==S-1?(int64_t)S*D:k_row_stride)+(int64_t)j*D'),
        }
    return table[arm]
