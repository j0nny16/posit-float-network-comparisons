// resnet.cpp: ResNet-20 of nets/resnet.hpp against the same network in LibTorch, from the same start values on the same
// 64 images of CIFAR-10: the outputs and the gradients of all parameters, in training mode. Then the running statistics
// of the batch normalizations in eval mode, after that step.
//   - float32 with the layers of positnn/rounded and nothing rounded: about as close as LibTorch in float32
//   - posit<16,2> and posit<32,2> with the layers of PositNN: as close as their precision allows
// The reference is LibTorch in double. With POSITNN_CONV2D_GRADIENT_SUM, as in CMakeLists.txt, convolutions and batch
// normalizations of PositNN take the sum over the batch for the gradients of their parameters, not the mean
// Returns 1 if anything is off.
#include <cmath>
#include <cstdio>
#include <positnn/positnn>
#include <positnn/rounded/layers.hpp>
#include "../nets/resnet.hpp"
#include "../src/cifar.hpp"
#include "../src/float_resnet.hpp"
#include "../src/start_values.hpp"
#include "../src/types.hpp"

namespace {
struct Floats { using Forward = float; using Backward = float; using Gradient = float; using Optimizer = float; using Loss = float; };
int failed = 0;
void check(bool good, const std::string& what) { std::printf("%s  %s\n", good ? "ok    " : "FAILED", what.c_str()); std::fflush(stdout); failed += !good; }

// The relative distance of two lists of numbers
double distance(const std::vector<double>& a, const std::vector<double>& b) {
	double d = 0, n = 0;
	for (std::size_t i = 0; i < a.size(); ++i) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
	return n > 0 ? std::sqrt(d / n) : std::sqrt(d);
}
std::vector<double> of(const torch::Tensor& t) {
	const torch::Tensor x = t.detach().to(torch::kFloat64).contiguous();
	return std::vector<double>(x.data_ptr<double>(), x.data_ptr<double>() + x.numel());
}

struct Reference {
	std::vector<double> output;
	std::vector<std::vector<double>> gradients;
	std::vector<double> after;                           // the outputs in eval mode after the step
};

// LibTorch: one step of Adam, in double for the reference, in float32 to see how close float32 comes
Reference reference(const Batch& b, unsigned seed, torch::Dtype kind) {
	torch::manual_seed(seed);
	torch::nn::ModuleHolder<float_nets::ResnetImpl> net(std::make_shared<float_nets::ResnetImpl>());
	std::vector<std::vector<std::int64_t>> shapes;
	for (const torch::Tensor& p : net->parameters()) shapes.push_back(p.sizes().vec());
	const auto values = start_values(shapes, seed, false);
	{
		const torch::NoGradGuard none;
		std::size_t i = 0;
		for (torch::Tensor& p : net->parameters()) { p.copy_(torch::tensor(values[i]).reshape(p.sizes())); ++i; }
	}
	net->to(kind);
	net->train();
	const torch::Tensor x = torch::tensor(b.input).to(kind).reshape({ -1, 3, 32, 32 });
	const torch::Tensor y = torch::tensor(std::vector<std::int64_t>(b.label.begin(), b.label.end()));
	torch::optim::Adam adam(net->parameters(), torch::optim::AdamOptions(1e-3));
	const torch::Tensor out = net->forward(x);
	torch::nn::functional::cross_entropy(out, y).backward();
	Reference r;
	r.output = of(out);
	for (const torch::Tensor& p : net->parameters()) r.gradients.push_back(of(p.grad()));
	adam.step();
	net->eval();
	const torch::NoGradGuard none;
	r.after = of(net->forward(x));
	return r;
}

template<class T, bool rounded_layers, bool scaling = false>
void compare(const char* name, const Batch& b, unsigned seed, const Reference& r, double tolerance, double gradient_tolerance, bool sums) {
	using F = typename T::Forward;
	using O = typename T::Optimizer;
	Resnet<T> net;
	auto& parameters = net.parameters();
	std::vector<std::vector<std::size_t>> shapes;
	for (auto const& p : parameters) shapes.push_back(p.weight.shape());
	check(parameters.size() == r.gradients.size(), std::string(name) + ": " + std::to_string(parameters.size()) + " parameters, as in LibTorch");
	if (parameters.size() != r.gradients.size()) return;
	const auto values = start_values(shapes, seed, false);
	for (std::size_t n = 0; n < values.size(); ++n) {
		for (std::size_t i = 0; i < values[n].size(); ++i) parameters[n].weight[i] = O(values[n][i]);
		parameters[n].update();
	}
	if constexpr (scaling) net.scale_tensors();
	Adam<O> adam(parameters, AdamOptions<O>(1e-3));
	net.train();
	StdTensor<F> x({ b.size(), 3, 32, 32 });
	for (std::size_t i = 0; i < x.size(); ++i) x[i] = F(b.input[i]);
	const StdTensor<F> out = net.forward(x);
	std::vector<double> output(out.size());
	for (std::size_t i = 0; i < out.size(); ++i) output[i] = std::ldexp(double(out[i]), out.exponent());
	char line[200];
	std::snprintf(line, sizeof line, "%s: outputs, distance %.2g", name, distance(output, r.output));
	check(distance(output, r.output) < tolerance, line);
	adam.zero_grad();
	if constexpr (rounded_layers) {
		// the gradient of the loss of every image, as run_rounded.cpp has it
		StdTensor<float> delta(out.shape());
		for (std::size_t i = 0; i < b.size(); ++i) {
			double most = out[i * 10], all = 0;
			for (std::size_t k = 0; k < 10; ++k) most = std::fmax(most, double(out[i * 10 + k]));
			for (std::size_t k = 0; k < 10; ++k) all += std::exp(double(out[i * 10 + k]) - most);
			for (std::size_t k = 0; k < 10; ++k) delta[i * 10 + k] = float(std::exp(double(out[i * 10 + k]) - most) / all - (k == b.label[i] ? 1.0 : 0.0));
		}
		net.backward(delta);
	}
	else {
		StdTensor<unsigned short> labels({ b.size() });
		for (std::size_t i = 0; i < b.size(); ++i) labels[i] = b.label[i];
		if constexpr (scaling) {
			cross_entropy_loss<O, O, unsigned short, typename T::Loss> loss(scale::plain<O>(out), labels, Reduction::Mean);
			loss.template backward_scaled<typename T::Backward>(net);
		}
		else {
		cross_entropy_loss<F, typename T::Backward, unsigned short, typename T::Loss> loss(out, labels, Reduction::Mean);
		loss.backward(net);
		}
	}
	double worst = 0;
	std::size_t at = 0;
	for (std::size_t n = 0; n < parameters.size(); ++n) {
		std::vector<double> g(parameters[n].gradient.size());
		const double part = sums && n + 2 < parameters.size() ? 1.0 / double(b.size()) : 1.0;     // the last two are those of the linear layer
		for (std::size_t i = 0; i < g.size(); ++i) g[i] = double(parameters[n].gradient[i]) * part;
		const double d = distance(g, r.gradients[n]);
		if (std::getenv("EVERY")) std::printf("    %2zu %-16s %.3g\n", n, ("{" + std::to_string(g.size()) + "}").c_str(), d);
		if (!(d <= worst)) { worst = d; at = n; }
	}
	std::snprintf(line, sizeof line, "%s: gradients of all %zu parameters, largest distance %.2g (parameter %zu)", name, parameters.size(), worst, at);
	check(worst < gradient_tolerance, line);
	adam.step();
	net.eval();
	const StdTensor<F> later = net.forward(x);
	std::vector<double> after(later.size());
	for (std::size_t i = 0; i < later.size(); ++i) after[i] = std::ldexp(double(later[i]), later.exponent());
	std::snprintf(line, sizeof line, "%s: after one step of Adam, in eval mode, distance %.2g", name, distance(after, r.after));
	check(distance(after, r.after) < 10 * tolerance, line);
}
}

int main() {
	Options o;
	o.seed = 3;
	const Cifar test(std::string(PROJECT_FOLDER) + "/data/CIFAR10/cifar-10-batches-bin", o, false);
	const Batch b = test.batch(0, 0, 64);
	const Reference r = reference(b, o.seed, torch::kFloat64), single = reference(b, o.seed, torch::kFloat32);
	double worst = distance(single.output, r.output);
	for (std::size_t n = 0; n < r.gradients.size(); ++n) worst = std::fmax(worst, distance(single.gradients[n], r.gradients[n]));
	std::printf("LibTorch in float32 against double: largest distance %.2g\n", worst);
#ifdef POSITNN_CONV2D_GRADIENT_SUM
	const bool sums = true;
#else
	const bool sums = false;
#endif
	compare<Floats, true>("float32, layers of positnn/rounded", b, o.seed, r, 3 * worst, 3 * worst, false);
	compare<Types<32, 2>, false>("posit<32,2>", b, o.seed, r, 1e-4, 1e-4, sums);
	// The gradients of the batch normalizations come from large numbers that cancel: float32 loses three of its seven
	// digits there, posit<16,2> has about four
	compare<RoleTypes<16, 2, 16, 2, 16, 2, 32, 2>, false>("posit<16,2>, optimizer posit<32,2>", b, o.seed, r, 3e-2, 0.3, sums);
	compare<RoleTypes<16, 2, 16, 2, 16, 2, 32, 2>, false, true>("posit<16,2>, a scale for every tensor", b, o.seed, r, 3e-2, 0.1, false);
	compare<RoleTypes<12, 1, 12, 1, 12, 1, 32, 2>, false, true>("posit<12,1>, a scale for every tensor", b, o.seed, r, 0.1, 0.5, false);
	compare<RoleTypes<8, 2, 8, 2, 8, 2, 32, 2>, false, true>("posit<8,2>, a scale for every tensor", b, o.seed, r, 1, 2, false);
	std::printf("%s\n", failed ? "SOME CHECKS FAILED" : "all good");
	return failed ? 1 : 0;
}
