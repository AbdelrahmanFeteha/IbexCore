#ifndef CONV1D_OPT_H
#define CONV1D_OPT_H

/*
 * 1D convolution kernels using the Ibex custom MAC instructions.
 *
 * Tensor layouts:
 *   inp[L][C_in]            — each int holds 4 packed 8-bit activations (so C_in
 *                             counts groups of 4 channels)
 *   fil[C_out][K][C_in * U] — U = 4 (8-bit), 2 (4-bit), 1 (2-bit)
 *   out[L_out][C_out]
 *   pad[2] = {left, right}
 *
 * Each iteration accumulates `nn_mac_Nb` over the packed weights for one
 * (input-channel-group, kernel-pos) tuple, then `neur_res` requantizes.
 */

/* ---------- 8-bit weight kernel ---------- */
void conv1_8bits(int in_dim[2], int fil_dim[3], int out_dim[2],
                 int inp[in_dim[0]][in_dim[1]],
                 const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2] << 2],
                 const int bias[fil_dim[0]],
                 int out[out_dim[0]][out_dim[1]],
                 int strides, int pad[2],
                 const int bias_shift_mode[],
                 const int quantized_multiplier,
                 const int out_shift_rl) {

    int i, j, k, m, res, k1, str1, w, in_cnn, bias_val;

    for (i = 0; i < out_dim[1]; i++) {              // output channel
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {          // output position
            bias_val = bias[i];
            asm volatile("neur_init %0, %1, %2\n" : "=r"(res)
                         : "r"(bias_val), "r"(bias_shift_mode[i]) :);
            str1 += strides;
            for (k = 0; k < fil_dim[1]; k++) {      // kernel position
                k1 = str1 + k;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    for (m = 0; m < fil_dim[2]; m++) {   // input channel group
                        in_cnn = inp[k1][m];
                        w = fil[i][k][4*m];
                        asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                     : "r"(w), "r"(in_cnn) :);
                        w = fil[i][k][4*m + 1];
                        asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                     : "r"(w), "r"(in_cnn) :);
                        w = fil[i][k][4*m + 2];
                        asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                     : "r"(w), "r"(in_cnn) :);
                        w = fil[i][k][4*m + 3];
                        asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                     : "r"(w), "r"(in_cnn) :);
                    }
                }
            }
            asm volatile("neur_res %0, %1, %2\n" : "=r"(res)
                         : "r"(quantized_multiplier), "r"(out_shift_rl) :);
            out[j][i] = res;
        }
    }
}

/*
 * Single-input-channel variant — used for the first conv (1 → C_out) where
 * we can't form a packed channel group. We still need the 4 weight reads
 * because the MAC instruction unconditionally processes 4 lanes.
 */
void conv1_8bits_1ch(int in_dim[2], int fil_dim[3], int out_dim[2],
                     int inp[in_dim[0]][in_dim[1]],
                     const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2] << 2],
                     const int bias[fil_dim[0]],
                     int out[out_dim[0]][out_dim[1]],
                     int strides, int pad[2],
                     const int bias_shift_mode[],
                     const int quantized_multiplier,
                     const int out_shift_rl) {

    int i, j, k, res, k1, str1, w, in_cnn, bias_val;

    for (i = 0; i < out_dim[1]; i++) {
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {
            bias_val = bias[i];
            asm volatile("neur_init %0, %1, %2\n" : "=r"(res)
                         : "r"(bias_val), "r"(bias_shift_mode[i]) :);
            str1 += strides;
            for (k = 0; k < fil_dim[1]; k++) {
                k1 = str1 + k;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    in_cnn = inp[k1][0];
                    w = fil[i][k][0];
                    asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                 : "r"(w), "r"(in_cnn) :);
                    w = fil[i][k][1];
                    asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                 : "r"(w), "r"(in_cnn) :);
                    w = fil[i][k][2];
                    asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                 : "r"(w), "r"(in_cnn) :);
                    w = fil[i][k][3];
                    asm volatile("nn_mac_8b %0, %1, %2\n" : "=r"(res)
                                 : "r"(w), "r"(in_cnn) :);
                }
            }
            asm volatile("neur_res %0, %1, %2\n" : "=r"(res)
                         : "r"(quantized_multiplier), "r"(out_shift_rl) :);
            out[j][i] = res;
        }
    }
}

/* ---------- 4-bit weight kernel ---------- */
void conv1_4bits(int in_dim[2], int fil_dim[3], int out_dim[2],
                 int inp[in_dim[0]][in_dim[1]],
                 const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2] << 1],
                 const int bias[fil_dim[0]],
                 int out[out_dim[0]][out_dim[1]],
                 int strides, int pad[2],
                 const int bias_shift_mode[],
                 const int quantized_multiplier,
                 const int out_shift_rl) {

    int i, j, k, m, res, k1, str1, w, in_cnn, bias_val;

    for (i = 0; i < out_dim[1]; i++) {
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {
            bias_val = bias[i];
            asm volatile("neur_init %0, %1, %2\n" : "=r"(res)
                         : "r"(bias_val), "r"(bias_shift_mode[i]) :);
            str1 += strides;
            for (k = 0; k < fil_dim[1]; k++) {
                k1 = str1 + k;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    for (m = 0; m < fil_dim[2]; m++) {
                        in_cnn = inp[k1][m];
                        w = fil[i][k][2*m];
                        asm volatile("nn_mac_4b %0, %1, %2\n" : "=r"(res)
                                     : "r"(w), "r"(in_cnn) :);
                        w = fil[i][k][2*m + 1];
                        asm volatile("nn_mac_4b %0, %1, %2\n" : "=r"(res)
                                     : "r"(w), "r"(in_cnn) :);
                    }
                }
            }
            asm volatile("neur_res %0, %1, %2\n" : "=r"(res)
                         : "r"(quantized_multiplier), "r"(out_shift_rl) :);
            out[j][i] = res;
        }
    }
}

void conv1_4bits_1ch(int in_dim[2], int fil_dim[3], int out_dim[2],
                     int inp[in_dim[0]][in_dim[1]],
                     const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2] << 1],
                     const int bias[fil_dim[0]],
                     int out[out_dim[0]][out_dim[1]],
                     int strides, int pad[2],
                     const int bias_shift_mode[],
                     const int quantized_multiplier,
                     const int out_shift_rl) {

    int i, j, k, res, k1, str1, w, in_cnn, bias_val;

    for (i = 0; i < out_dim[1]; i++) {
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {
            bias_val = bias[i];
            asm volatile("neur_init %0, %1, %2\n" : "=r"(res)
                         : "r"(bias_val), "r"(bias_shift_mode[i]) :);
            str1 += strides;
            for (k = 0; k < fil_dim[1]; k++) {
                k1 = str1 + k;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    in_cnn = inp[k1][0];
                    w = fil[i][k][0];
                    asm volatile("nn_mac_4b %0, %1, %2\n" : "=r"(res)
                                 : "r"(w), "r"(in_cnn) :);
                    w = fil[i][k][1];
                    asm volatile("nn_mac_4b %0, %1, %2\n" : "=r"(res)
                                 : "r"(w), "r"(in_cnn) :);
                }
            }
            asm volatile("neur_res %0, %1, %2\n" : "=r"(res)
                         : "r"(quantized_multiplier), "r"(out_shift_rl) :);
            out[j][i] = res;
        }
    }
}

/* ---------- 2-bit weight kernel ---------- */
void conv1_2bits(int in_dim[2], int fil_dim[3], int out_dim[2],
                 int inp[in_dim[0]][in_dim[1]],
                 const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2]],
                 const int bias[fil_dim[0]],
                 int out[out_dim[0]][out_dim[1]],
                 int strides, int pad[2],
                 const int bias_shift_mode[],
                 const int quantized_multiplier,
                 const int out_shift_rl) {

    int i, j, k, m, res, k1, str1, w, in_cnn, bias_val;

    for (i = 0; i < out_dim[1]; i++) {
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {
            bias_val = bias[i];
            asm volatile("neur_init %0, %1, %2\n" : "=r"(res)
                         : "r"(bias_val), "r"(bias_shift_mode[i]) :);
            str1 += strides;
            for (k = 0; k < fil_dim[1]; k++) {
                k1 = str1 + k;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    for (m = 0; m < fil_dim[2]; m++) {
                        in_cnn = inp[k1][m];
                        w = fil[i][k][m];
                        asm volatile("nn_mac_2b %0, %1, %2\n" : "=r"(res)
                                     : "r"(w), "r"(in_cnn) :);
                    }
                }
            }
            asm volatile("neur_res %0, %1, %2\n" : "=r"(res)
                         : "r"(quantized_multiplier), "r"(out_shift_rl) :);
            out[j][i] = res;
        }
    }
}

void conv1_2bits_1ch(int in_dim[2], int fil_dim[3], int out_dim[2],
                     int inp[in_dim[0]][in_dim[1]],
                     const int fil[fil_dim[0]][fil_dim[1]][1],
                     const int bias[fil_dim[0]],
                     int out[out_dim[0]][out_dim[1]],
                     int strides, int pad[2],
                     const int bias_shift_mode[],
                     const int quantized_multiplier,
                     const int out_shift_rl) {

    int i, j, k, res, k1, str1, w, in_cnn, bias_val;

    for (i = 0; i < out_dim[1]; i++) {
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {
            bias_val = bias[i];
            asm volatile("neur_init %0, %1, %2\n" : "=r"(res)
                         : "r"(bias_val), "r"(bias_shift_mode[i]) :);
            str1 += strides;
            for (k = 0; k < fil_dim[1]; k++) {
                k1 = str1 + k;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    in_cnn = inp[k1][0];
                    w = fil[i][k][0];
                    asm volatile("nn_mac_2b %0, %1, %2\n" : "=r"(res)
                                 : "r"(w), "r"(in_cnn) :);
                }
            }
            asm volatile("neur_res %0, %1, %2\n" : "=r"(res)
                         : "r"(quantized_multiplier), "r"(out_shift_rl) :);
            out[j][i] = res;
        }
    }
}

/* ---------- Global average pooling on packed activation buffers ----------
 *
 * inp[L][C_groups] — each 32-bit word holds 4 uint8 activations (MSByte = lane 0)
 * out[C_groups]    — same packing
 *
 * Unpacks 4 lanes, sums over L, integer-divides by L, repacks.
 */
void global_avgpool1_packed(int L, int C_groups,
                             int inp[L][C_groups],
                             int out[C_groups]) {
    int g, l, w;
    int s0, s1, s2, s3;
    for (g = 0; g < C_groups; g++) {
        s0 = 0; s1 = 0; s2 = 0; s3 = 0;
        for (l = 0; l < L; l++) {
            w = inp[l][g];
            s0 += (w >> 24) & 0xFF;
            s1 += (w >> 16) & 0xFF;
            s2 += (w >>  8) & 0xFF;
            s3 += (w      ) & 0xFF;
        }
        out[g] = (((s0 / L) & 0xFF) << 24) |
                 (((s1 / L) & 0xFF) << 16) |
                 (((s2 / L) & 0xFF) <<  8) |
                 (((s3 / L) & 0xFF)      );
    }
}

#endif  /* CONV1D_OPT_H */
