// The stream the engine computes on. The legacy default stream (0) unless HOUSHO_STREAM=1, which makes a stream of
// its own (blocking, so that the synchronous calls on the default stream still order after it); a stream of its own
// is what stream capture into a CUDA graph needs. With the variable unset every call is what it was before.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
namespace housho::native::cuda {
cudaStream_t hs();
bool capturing();          // a step is being captured into a graph: no readback, no wait on outside events
void set_capturing(bool on);
void graph_begin();        // start capturing the compute stream (needs HOUSHO_STREAM=1)
size_t graph_end();        // end the capture and instantiate; returns the number of nodes
void graph_launch();       // run the captured step again on the compute stream
// HOUSHO_GRAPH=1: the kernel section of every decode step as a cached graph (see model.cu)
struct GraphStats {
    long captures = 0, reuses = 0, launches = 0, evictions = 0, cached = 0, cached_max = 0;
    double capture_s = 0, launch_s = 0;      // host time of capture + instantiate, and of cudaGraphLaunch
    size_t vram_bytes = 0, nodes = 0;        // device memory taken by instantiated graphs (free memory before - after), nodes of the last capture
};
const GraphStats & graph_stats();
}
