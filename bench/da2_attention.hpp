// Injected into the QAIRT 2.53 converter output by da2_attention.py.
// All intermediate tensors inherit the original quantization encodings.
#include <array>
#include <string>
#include <vector>

namespace e4 {
using namespace qnn_wrapper_api;

struct Pieces {
    std::vector<std::string> names;
    std::vector<const char*> inputs;
    std::vector<std::array<uint32_t, 4>> shapes;
    std::vector<Qnn_Tensor_t> tensors;

    Pieces(const Qnn_Tensor_t& base, unsigned axis, unsigned step) {
        const auto& t = base.v2;
        for (unsigned start = 0; start < t.dimensions[axis];) {
            names.push_back(std::string(t.name) + "_part" + std::to_string(start));
            shapes.push_back({t.dimensions[0], t.dimensions[1], t.dimensions[2], t.dimensions[3]});
            // Merge a short final fragment (778 % 128 == 10) into its predecessor.
            const auto remaining = t.dimensions[axis] - start;
            shapes.back()[axis] = remaining < step + step/2 ? remaining : step;
            start += shapes.back()[axis];
        }
        for (size_t i = 0; i < names.size(); ++i) {
            inputs.push_back(names[i].c_str());
            tensors.push_back(base);
            auto& v = tensors.back().v2;
            v.id = 0;
            v.name = inputs.back();
            v.dimensions = shapes[i].data();
        }
    }
};

static ModelError_t split(QnnModel& model, const char* source, Qnn_Param_t axis,
                          unsigned step, Pieces& pieces) {
    const std::string name = std::string(source) + "_split";
    const std::string param = name + "_indices";
    uint32_t count = pieces.tensors.size() - 1;
    std::vector<uint32_t> cuts;
    for (unsigned i = 1; i <= count; ++i) cuts.push_back(i * step);
    Qnn_Param_t params[] = {axis, QNN_PARAM_INIT};
    params[1].name = QNN_OP_SPLIT_PARAM_SPLIT_INDEX;
    params[1].paramType = QNN_PARAMTYPE_TENSOR;
    auto& index = params[1].tensorParam;
    index.version = QNN_TENSOR_VERSION_2;
    index.v2 = QNN_TENSOR_V2_INIT;
    index.v2.name = param.c_str();
    index.v2.type = QNN_TENSOR_TYPE_STATIC;
    index.v2.dataType = QNN_DATATYPE_UINT_32;
    index.v2.rank = 1;
    index.v2.dimensions = &count;
    index.v2.memType = QNN_TENSORMEMTYPE_RAW;
    index.v2.clientBuf = {cuts.data(), uint32_t(cuts.size() * sizeof(uint32_t))};
    return model.addNode(QNN_OPCONFIG_VERSION_1, name.c_str(), "qti.aisw", QNN_OP_SPLIT,
                         params, 2, &source, 1, pieces.tensors.data(), count + 1);
}

static ModelError_t attention(QnnModel& model, bool heads, const char* q, const char* k,
                              const char* v, Qnn_Tensor_t logits, Qnn_Tensor_t prob,
                              Qnn_Tensor_t out, Qnn_Param_t* qk, Qnn_Param_t* soft,
                              Qnn_Param_t* av) {
    const unsigned dim = heads ? 1 : 2;
    const unsigned step = heads ? 2 : 128;
    ModelError_t err = MODEL_NO_ERROR;
    const char* name = out.v2.name;
    Qnn_Tensor_t query{}, key{}, value{};
    VALIDATE(model.getQnnTensor(name, q, query), err);
    VALIDATE(model.getQnnTensor(name, k, key), err);
    VALIDATE(model.getQnnTensor(name, v, value), err);
    Qnn_Param_t axis = QNN_PARAM_INIT;
    axis.name = "axis";
    axis.paramType = QNN_PARAMTYPE_SCALAR;
    axis.scalarParam.dataType = QNN_DATATYPE_UINT_32;
    axis.scalarParam.uint32Value = dim;
    Pieces qs(query, dim, step), ks(key, 1, step), vs(value, 1, step);
    Pieces scores(logits, dim, step), probs(prob, dim, step), result(out, dim, step);
    VALIDATE(split(model, q, axis, step, qs), err);
    if (heads) {
        VALIDATE(split(model, k, axis, step, ks), err);
        VALIDATE(split(model, v, axis, step, vs), err);
    }
    // Split queries or independent heads only. Every softmax sees all 778 keys.
    for (size_t i = 0; i < result.inputs.size(); ++i) {
        const char* lhs[] = {qs.inputs[i], heads ? ks.inputs[i] : k};
        const char* rhs[] = {probs.inputs[i], heads ? vs.inputs[i] : v};
        VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, scores.inputs[i], "qti.aisw",
                                QNN_OP_MAT_MUL, qk, 2, lhs, 2, &scores.tensors[i], 1), err);
        VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, probs.inputs[i], "qti.aisw",
                                QNN_OP_SOFTMAX, soft, 2, &scores.inputs[i], 1, &probs.tensors[i], 1), err);
        VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, result.inputs[i], "qti.aisw",
                                QNN_OP_MAT_MUL, av, 2, rhs, 2, &result.tensors[i], 1), err);
    }
    return model.addNode(QNN_OPCONFIG_VERSION_1, name, "qti.aisw", QNN_OP_CONCAT, &axis, 1,
                         result.inputs.data(), result.inputs.size(), &out, 1);
}
} // namespace e4
