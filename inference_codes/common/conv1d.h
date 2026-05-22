#ifndef CONV1D_H
#define CONV1D_H

/*
 * 1D convolution — reference implementation, no custom MAC instructions.
 *
 * Tensor layouts:
 *   inp[in_dim[0]][in_dim[1]]            = [L_in][C_in]
 *   fil[fil_dim[0]][fil_dim[1]][fil_dim[2]] = [C_out][K][C_in]
 *   out[out_dim[0]][out_dim[1]]          = [L_out][C_out]
 *
 *   pad[2] = {left_pad, right_pad}
 *   strides = single integer stride along L
 *
 * Requantization (mirrors conv2d.h):
 *   quant_prod = quantized_multiplier * res + (1 << (out_shift_rl - 1));
 *   quant_prod = quant_prod >> out_shift_rl;
 *   clamp to [0, 255] if relu else [-128, 127]
 */
void conv1(int in_dim[2], int fil_dim[3], int out_dim[2],
           int inp[in_dim[0]][in_dim[1]],
           const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2]],
           const int bias[fil_dim[0]],
           int out[out_dim[0]][out_dim[1]],
           int strides, int pad[2],
           const int bias_shift_mode, const int quantized_multiplier,
           const int out_shift_rl, int relu) {

    int i, j, k, m, res, k1, str1, quant_prod;

    for (i = 0; i < out_dim[1]; i++) {           // output channel
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {       // output position along L
            res = bias[i];
            str1 += strides;
            for (k = 0; k < fil_dim[1]; k++) {   // kernel position
                k1 = str1 + k;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    for (m = 0; m < fil_dim[2]; m++) {   // input channel
                        res += inp[k1][m] * fil[i][k][m];
                    }
                }
            }

            quant_prod = quantized_multiplier * res + (1 << (out_shift_rl - 1));
            quant_prod = quant_prod >> out_shift_rl;

            if (relu == 1) {
                if (quant_prod < 0)   quant_prod = 0;
                if (quant_prod > 255) quant_prod = 255;
            } else {
                if (quant_prod < -128) quant_prod = -128;
                if (quant_prod >  127) quant_prod =  127;
            }

            out[j][i] = quant_prod;
        }
    }
}

/*
 * 1D max pool. inp: [L][C], out: [L_out][C].
 */
void maxpool1(int in_dim[2], int out_dim[2],
              int inp[in_dim[0]][in_dim[1]],
              int out[out_dim[0]][out_dim[1]],
              int pool_size, int strides) {

    int i, m, d, max_value, value, k1, str1;

    for (d = 0; d < out_dim[1]; d++) {
        str1 = 0;
        for (i = 0; i < out_dim[0]; i++) {
            if (i != 0) str1 += strides;
            max_value = 0;
            for (m = 0; m < pool_size; m++) {
                k1 = str1 + m;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    value = inp[k1][d];
                    if (value > max_value) max_value = value;
                }
            }
            out[i][d] = max_value;
        }
    }
}

/*
 * 1D average pool. inp: [L][C], out: [L_out][C].
 */
void avgpool1(int in_dim[2], int out_dim[2],
              int inp[in_dim[0]][in_dim[1]],
              int out[out_dim[0]][out_dim[1]],
              int pool_size, int strides) {

    int i, m, d, avg_value, value, k1, str1;

    for (d = 0; d < out_dim[1]; d++) {
        str1 = 0;
        for (i = 0; i < out_dim[0]; i++) {
            if (i != 0) str1 += strides;
            avg_value = 0;
            for (m = 0; m < pool_size; m++) {
                k1 = str1 + m;
                if (k1 >= 0 && k1 < in_dim[0]) {
                    value = inp[k1][d];
                    avg_value += value;
                }
            }
            avg_value = avg_value / pool_size;
            out[i][d] = avg_value;
        }
    }
}

/*
 * Global 1D average pool — collapses entire L dimension to a single value per channel.
 * inp: [L][C], out: [C].
 */
void global_avgpool1(int in_dim[2], int inp[in_dim[0]][in_dim[1]], int out[in_dim[1]]) {

    int d, i, sum;
    for (d = 0; d < in_dim[1]; d++) {
        sum = 0;
        for (i = 0; i < in_dim[0]; i++) {
            sum += inp[i][d];
        }
        out[d] = sum / in_dim[0];
    }
}

/*
 * Flatten 1D feature map to vector. inp: [L][C] -> out: [L*C], C-major.
 */
void flatten1(int in_dim[2], int inp[in_dim[0]][in_dim[1]], int out[]) {

    int index = 0;
    for (int i = 0; i < in_dim[1]; i++) {       // channel outer
        for (int j = 0; j < in_dim[0]; j++) {   // length inner
            out[index++] = inp[j][i];
        }
    }
}

#endif  /* CONV1D_H */
