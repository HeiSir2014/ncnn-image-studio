#pragma once

#include "net.h"

namespace ksr {

struct KsrGridContext {
    int h_tok = 0;
    int w_tok = 0;
};

void register_ksr_ops(ncnn::Net& net, const KsrGridContext* grid_ctx);

} // namespace ksr
