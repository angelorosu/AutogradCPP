#include <iostream>
#include "tensor.hpp"
#include "graph.hpp"
#include "optimizer.hpp"
#include "layers.hpp"
#include "loss.hpp"

void test_linear_layer() {
    std::cout << "\n=== TEST: Linear Layer (y = 2x + 1) ===\n";
    
    Graph g;
    Linear layer(g, 1, 1);  // 1 input -> 1 output
    Adam optimizer(0.01);
    
    // Training data
    double X[] = {0, 1, 2, 3, 4};
    double Y[] = {1, 3, 5, 7, 9};
    
    for (int epoch = 0; epoch < 500; ++epoch) {
        double total_loss = 0.0;
        
        for (int i = 0; i < 5; ++i) {
            NodeID x = g.value(Tensor(1, 1, X[i]));
            NodeID target = g.value(Tensor(1, 1, Y[i]));
            
            NodeID pred = layer.forward(g, x);
            NodeID loss = Loss::mse(g, pred, target);
            
            total_loss += g.arena[loss].data.data[0];
            
            g.zero_grads();
            g.backward(loss);
            optimizer.step(g);
        }
        
        if (epoch % 100 == 0) {
            std::cout << "Epoch " << epoch << " | Loss: " << total_loss / 5 << "\n";
        }
    }
    
    std::cout << "✓ Linear layer test complete!\n";
}

int main() {
    test_linear_layer();
    return 0;
}
