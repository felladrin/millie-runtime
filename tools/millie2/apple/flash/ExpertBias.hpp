#pragma once
#include "gguf.h"
#include "llama.h"
#include <cmath>
#include <cstdlib>
#include <limits.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace millie2::flash {

// The type of the routed expert weights, from the GGUF headers alone: no tensor data is read.
// A split model keeps its experts in later shards, so every shard's header is searched.
inline ggml_type routedExpertType(const std::string &path) {
    using Header=std::unique_ptr<gguf_context,decltype(&gguf_free)>;
    const auto open=[](const std::string &file) {
        gguf_init_params params{true,nullptr};
        Header header(gguf_init_from_file(file.c_str(),params),gguf_free);
        if(!header)throw std::runtime_error("Cannot read GGUF header: "+file);
        return header;
    };
    Header header=open(path);
    int count=1;
    if(const int64_t key=gguf_find_key(header.get(),"split.count");key>=0) {
        if(gguf_get_kv_type(header.get(),key)!=GGUF_TYPE_UINT16)
            throw std::runtime_error("GGUF split.count is not a uint16: "+path);
        count=gguf_get_val_u16(header.get(),key);
    }
    char prefix[PATH_MAX]{};
    if(count>1 && !llama_split_prefix(prefix,sizeof prefix,path.c_str(),0,count))
        throw std::runtime_error("Not the first shard of a split GGUF: "+path);
    for(int split=0;split<count;++split) {
        if(split) {
            char shard[PATH_MAX]{};
            llama_split_path(shard,sizeof shard,prefix,split,count);
            header=open(shard);
        }
        for(int64_t i=0;i<gguf_get_n_tensors(header.get());++i) {
            if(std::string(gguf_get_tensor_name(header.get(),i)).find("_exps.weight")!=std::string::npos)
                return gguf_get_tensor_type(header.get(),i);
        }
    }
    throw std::runtime_error("No routed expert weights in "+path);
}

inline bool fullPrecision(ggml_type type) {
    return type==GGML_TYPE_BF16 || type==GGML_TYPE_F16 || type==GGML_TYPE_F32;
}

// PHONE_BIAS adds a bonus to the router score of every expert already in the cache,
// trading the router's exact top 8 for cache hits. Full-precision experts route exactly
// by default (Victor's decision, 17 Dec 2026); quantized models keep the profile's bonus.
// An explicit override wins either way. Returns the value to run with, or nullopt when
// PHONE_BIAS stays unset.
inline std::optional<std::string> expertBias(const std::optional<std::string> &configured,bool overridden,
        ggml_type experts) {
    const auto bias=!overridden && fullPrecision(experts) ? std::optional<std::string>("0") : configured;
    if(bias) {
        char *end=nullptr;
        const double value=std::strtod(bias->c_str(),&end);
        if(end==bias->c_str() || *end || !std::isfinite(value))
            throw std::invalid_argument("PHONE_BIAS must be a finite number (got '"+*bias+"')");
    }
    return bias;
}

}
