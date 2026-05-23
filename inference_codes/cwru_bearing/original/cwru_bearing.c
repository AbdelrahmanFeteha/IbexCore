#include "simple_system_common.h"
#include "cnn_weights.h"
#include "fully_connected.h"
#include "ibex_cnn_params.h"
#include "ibex_inputs.h"
#include "conv1d.h"

/* ------------------------------------------------------------------
 * CNN1D — CWRU bearing fault detection. 4 conv blocks + GAP + 2 FC.
 *
 * Layer chain (after BN folding in the Python exporter):
 *   conv1d 1→32   k=64 s=4 p=32  → ReLU
 *   conv1d 32→64  k=32 s=2 p=16  → ReLU
 *   conv1d 64→128 k=16 s=2 p=8   → ReLU
 *   conv1d 128→256 k=8 s=2 p=4   → ReLU + GAP-requant absorbed
 *   global_avgpool1 (256 → 256, length collapses)
 *   FC 256→64 + ReLU
 *   FC 64→2 (logits, no ReLU)
 *
 * Input: 4096 samples at 12kHz (CWRU drive-end vibration).
 * Labels: 0=Normal/Intact, 1=Fault (IR/OR/Ball).
 * ------------------------------------------------------------------ */

/* Length at each stage: floor((L + 2P - K) / S) + 1 */
#define L0 4096
#define L1 1025
#define L2  513
#define L3  257
#define L4  129

#define C0   1
#define C1  32
#define C2  64
#define C3 128
#define C4 256

#define K1 64
#define K2 32
#define K3 16
#define K4  8

#define S1 4
#define S2 2
#define S3 2
#define S4 2

#define P1 32
#define P2 16
#define P3  8
#define P4  4

#define FC_IN   C4
#define FC1_OUT 64
#define FC2_OUT  2

/* Global buffers — too large for stack. */
static int in_buf[L0][C0];
static int out1[L1][C1];
static int out2[L2][C2];
static int out3[L3][C3];
static int out4[L4][C4];
static int gap_out[C4];
static int fc1_out[FC1_OUT];
static int fc2_out[FC2_OUT];

void cwru_bearing(void) {
    int in_dim0[2]  = {L0, C0};
    int out_dim1[2] = {L1, C1};
    int out_dim2[2] = {L2, C2};
    int out_dim3[2] = {L3, C3};
    int out_dim4[2] = {L4, C4};

    int f_dim1[3] = {C1, K1, C0};
    int f_dim2[3] = {C2, K2, C1};
    int f_dim3[3] = {C3, K3, C2};
    int f_dim4[3] = {C4, K4, C3};

    int pad1[2] = {P1, P1};
    int pad2[2] = {P2, P2};
    int pad3[2] = {P3, P3};
    int pad4[2] = {P4, P4};

    for (int iter = 0; iter < NUM_SAMPLES; iter++) {

        for (int i = 0; i < L0; i++) {
            in_buf[i][0] = input[i][0][iter];
        }

        pcount_enable(1);

        conv1(in_dim0,  f_dim1, out_dim1, in_buf, F1, B1, out1, S1, pad1, SB1, MV1, SV1, 1);
        conv1(out_dim1, f_dim2, out_dim2, out1,   F2, B2, out2, S2, pad2, SB2, MV2, SV2, 1);
        conv1(out_dim2, f_dim3, out_dim3, out2,   F3, B3, out3, S3, pad3, SB3, MV3, SV3, 1);
        conv1(out_dim3, f_dim4, out_dim4, out3,   F4, B4, out4, S4, pad4, SB4, MV4, SV4, 1);

        global_avgpool1(out_dim4, out4, gap_out);

        mlp_layer(gap_out, fc1_out, FC_IN,   FC1_OUT, W1, B5, SB5, MV5, SV5, 1);
        mlp_layer(fc1_out, fc2_out, FC1_OUT, FC2_OUT, W2, B6, SB6, MV6, SV6, 0);

        pcount_enable(0);

        puts("Sample ");
        puthex(iter);
        puts(": logits=[");
        puthex(fc2_out[0]);
        puts(", ");
        puthex(fc2_out[1]);
        puts("]  pred=");
        puthex(fc2_out[0] > fc2_out[1] ? 0 : 1);
        puts("  label=");
        puthex(labels[iter]);
        puts("\n");
    }
}

int main(void) {
    pcount_enable(0);
    cwru_bearing();
    return 0;
}
