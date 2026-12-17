// Fails when the PHONE_BIAS defaults regress: 0 for full-precision experts,
// the profile's 0.5 for quantized ones, and an explicit override wins.
// Usage: millie-flash-bias-check [model.gguf expected-type]...
#include "../ExpertBias.hpp"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <vector>

namespace fs=std::filesystem;
using millie2::flash::expertBias;
using millie2::flash::routedExpertType;

static int failures=0;
#define CHECK(condition) do { if(!(condition)) { std::fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#condition); ++failures; } } while(0)

template<class Error,class Call> static bool throws(Call call) {
    try { call(); } catch(const Error &) { return true; } catch(...) {}
    return false;
}

// A header-only GGUF with the given tensors (name, type), and split.count when count > 0.
static void writeHeader(const fs::path &file,const std::vector<std::pair<const char *,ggml_type>> &tensors,int count) {
    ggml_init_params params{16*ggml_tensor_overhead(),nullptr,true};
    ggml_context *ctx=ggml_init(params);
    gguf_context *gguf=gguf_init_empty();
    if(count)gguf_set_val_u16(gguf,"split.count",uint16_t(count));
    for(const auto &[name,type]:tensors) {
        ggml_tensor *tensor=ggml_new_tensor_2d(ctx,type,256,2);
        ggml_set_name(tensor,name);
        gguf_add_tensor(gguf,tensor);
    }
    if(!gguf_write_to_file(gguf,file.c_str(),true))throw std::runtime_error("cannot write "+file.string());
    gguf_free(gguf);
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    const auto bias=[](std::optional<std::string> configured,bool overridden,ggml_type type) {
        return expertBias(configured,overridden,type);
    };
    const std::optional<std::string> none;

    // The quantized default comes from the stock profile.
    std::ifstream profileFile(MILLIE_FLASH_PROFILE);
    std::stringstream profile;
    profile<<profileFile.rdbuf();
    CHECK(profile.str().find("\"PHONE_BIAS\": \"0.5\"")!=std::string::npos);

    CHECK(bias("0.5",false,GGML_TYPE_BF16)==std::optional<std::string>("0"));
    CHECK(bias("0.5",false,GGML_TYPE_F16)==std::optional<std::string>("0"));
    CHECK(bias("1.5",false,GGML_TYPE_F32)==std::optional<std::string>("0"));
    CHECK(bias(none,false,GGML_TYPE_BF16)==std::optional<std::string>("0"));
    CHECK(bias("0.5",false,GGML_TYPE_Q4_0)==std::optional<std::string>("0.5"));
    CHECK(bias("1.5",false,GGML_TYPE_Q4_0)==std::optional<std::string>("1.5"));
    CHECK(bias("0.5",false,GGML_TYPE_Q8_0)==std::optional<std::string>("0.5"));
    CHECK(bias(none,false,GGML_TYPE_Q4_0)==none);
    CHECK(bias("0.5",true,GGML_TYPE_BF16)==std::optional<std::string>("0.5"));
    CHECK(bias("0",true,GGML_TYPE_Q4_0)==std::optional<std::string>("0"));
    CHECK(bias(none,true,GGML_TYPE_BF16)==none);
    for(const char *bad:{"","abc","0.5x","nan","inf"}) {
        CHECK(throws<std::invalid_argument>([&]{bias(bad,true,GGML_TYPE_BF16);}));
        CHECK(throws<std::invalid_argument>([&]{bias(bad,false,GGML_TYPE_Q4_0);}));
    }

    char pattern[]="/tmp/millie-bias-check-XXXXXX";
    if(!mkdtemp(pattern)) { std::perror("mkdtemp"); return 1; }
    const fs::path dir(pattern);
    writeHeader(dir/"bf16.gguf",{{"token_embd.weight",GGML_TYPE_BF16},{"blk.0.ffn_gate_exps.weight",GGML_TYPE_BF16}},0);
    CHECK(routedExpertType((dir/"bf16.gguf").string())==GGML_TYPE_BF16);
    writeHeader(dir/"q4-00001-of-00002.gguf",{{"token_embd.weight",GGML_TYPE_Q8_0}},2);
    writeHeader(dir/"q4-00002-of-00002.gguf",{{"blk.0.ffn_down_exps.weight",GGML_TYPE_Q4_0}},2);
    CHECK(routedExpertType((dir/"q4-00001-of-00002.gguf").string())==GGML_TYPE_Q4_0);
    CHECK(throws<std::runtime_error>([&]{routedExpertType((dir/"q4-00002-of-00002.gguf").string());}));
    writeHeader(dir/"dense.gguf",{{"token_embd.weight",GGML_TYPE_BF16}},0);
    CHECK(throws<std::runtime_error>([&]{routedExpertType((dir/"dense.gguf").string());}));
    CHECK(throws<std::runtime_error>([&]{routedExpertType((dir/"missing.gguf").string());}));
    fs::remove_all(dir);

    // Real models: pairs of (first shard, expected expert type name).
    for(int i=1;i+1<argc;i+=2) {
        const ggml_type type=routedExpertType(argv[i]);
        std::printf("%s experts, default PHONE_BIAS %s\n",ggml_type_name(type),bias("0.5",false,type).value_or("unset").c_str());
        CHECK(std::strcmp(ggml_type_name(type),argv[i+1])==0);
    }
    std::printf(failures?"expert bias check: %d failures\n":"expert bias check: ok\n",failures);
    return failures?1:0;
}
