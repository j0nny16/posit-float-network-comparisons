#pragma once
// trainer.hpp: a network with its loss and its optimizer, whatever it computes with
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct Options {
	std::string net, type, dataset = "MNIST";
	std::size_t epochs = 10, batches = 0, batch = 128;   // batches: stops an epoch after so many, 0: all images
	double rate = 1e-3, noise = 0.3, loss_scale = 1.0;
	unsigned seed = 42;
	bool dynamic_loss_scale = false;                     // posits: a loss scale that follows the gradients
	bool tensor_scale = false;                           // posits: one scale for every tensor
};

// Images one after the other, 28 x 28 each
struct Batch {
	std::vector<float> input, wanted;                    // wanted: the images without noise, for the autoencoders
	std::vector<unsigned short> label;                   // for the classifier
	std::size_t size() const { return input.size() / 784; }
};

class Trainer {
public:
	virtual ~Trainer() = default;
	virtual double train(const Batch&) = 0;              // one step; returns the mean loss
	struct Tested { double loss = 0; std::size_t correct = 0; std::vector<float> output; };      // the sum of the losses, and what came out
	virtual Tested test(const Batch&) = 0;
	virtual std::uint64_t digest() = 0;                  // a number for all bits of all parameters
	virtual std::string note() const { return ""; }      // for the line of an epoch
	virtual void report() const {}
};
