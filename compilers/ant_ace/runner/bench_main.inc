//-*-c-*-
// Benchmark runner for ANT-ACE generated code, included before the generated
// <model>.onnx.inc (same layout as fhe-cmplr/rtlib/ant/dataset/*.cxx).
//
// Usage: bench <inputs.txt> <report.json> <output_len>
// inputs.txt: "count n c h w" followed by count * n*c*h*w doubles.

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "common/rtlib.h"

static double Bench_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char* argv[]) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s <inputs.txt> <report.json> <output_len>\n", argv[0]);
    return 2;
  }
  FILE* in = fopen(argv[1], "r");
  FILE* out = fopen(argv[2], "w");
  if (in == NULL || out == NULL) {
    fprintf(stderr, "cannot open input/output files\n");
    return 2;
  }
  size_t count, n, c, h, w;
  if (fscanf(in, "%zu %zu %zu %zu %zu", &count, &n, &c, &h, &w) != 5) {
    fprintf(stderr, "bad input header\n");
    return 2;
  }
  size_t len     = n * c * h * w;
  int    out_len = atoi(argv[3]);
  double* buf    = (double*)malloc(len * sizeof(double));

  double t0 = Bench_now();
  Prepare_context();
  fprintf(out, "{\"keygen_s\": %.9f, \"samples\": [", Bench_now() - t0);

  for (size_t s = 0; s < count; ++s) {
    for (size_t i = 0; i < len; ++i) {
      if (fscanf(in, "%lf", &buf[i]) != 1) {
        fprintf(stderr, "bad input data\n");
        return 2;
      }
    }
    TENSOR* input = Alloc_tensor(n, c, h, w, buf);
    double  ta    = Bench_now();
    Prepare_input(input, "input");
    double tb = Bench_now();
    Run_main_graph();
    double  tc     = Bench_now();
    double* result = Handle_output("output");
    double  td     = Bench_now();

    fprintf(out, "%s{\"encrypt_s\": %.9f, \"eval_s\": %.9f, \"decrypt_s\": %.9f, \"y\": [",
            s ? ", " : "", tb - ta, tc - tb, td - tc);
    for (int i = 0; i < out_len; ++i) {
      fprintf(out, "%s%.17g", i ? ", " : "", result[i]);
    }
    fprintf(out, "]}");
    free(result);
    Free_tensor(input);
  }
  fprintf(out, "]}\n");
  Finalize_context();
  fclose(out);
  fclose(in);
  free(buf);
  return 0;
}
