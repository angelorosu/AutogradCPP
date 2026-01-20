#pragma once
#include <vector>
#include <cstddef>
#include <cstdint>
#include "node.hpp"

struct Graph
{
    std::vector<Node> arena;

    NodeID value(const Tensor& t);
    NodeID parameter(const Tensor& t);
    NodeID add(NodeID a_id, NodeID b_id);
    NodeID matmul(NodeID a_id, NodeID b_id);
    NodeID mul(NodeID a_id, NodeID b_id);
    NodeID div(NodeID a_id, NodeID b_id);
    


    NodeID relu(NodeID a_id);
    NodeID tanh(NodeID a_id);
    NodeID sigmoid(NodeID a_id);

    NodeID softmax(NodeID a_id);
    NodeID layer_norm(NodeID a_id);
    NodeID sqrt(NodeID a_id);
    NodeID mean(NodeID a_id);
    NodeID log(NodeID a_id); 
    


    void zero_grads();
    void backward(NodeID root);



private:
    void build_topo(NodeID v, std::vector<NodeID>& topo, std::vector<std::uint8_t>& seen);

};
