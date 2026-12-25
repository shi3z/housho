// Model-independent kernels of a decode step, shared by the GPU models: the kernels are those of model.cu (written
// for QwenGpu, which launches them directly as before); these entry points launch the same kernels on the compute
// stream for another model.
#pragma once

namespace housho::native::cuda {

// d_out[r] = d_src[d_rows[r]] for r < n_rows (rows of `width` floats)
void launch_take_rows(const float * d_src, const int * d_rows, int n_rows, int width, float * d_out);
// d_out[r] = index of the first maximum of row r of d_logits [n_rows][n_vocab]
void launch_argmax(const float * d_logits, int n_rows, int n_vocab, int * d_out);
// Sampling candidates per row (see k_candidates in model.cu): d_out [n_rows][1 + 2 * cap]
void launch_candidates(const float * d_logits, int n_rows, int n_vocab, const int * d_argmax, int k, int cap, int * d_out);

} // namespace housho::native::cuda
