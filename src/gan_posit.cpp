// gan_posit.cpp: the GAN with PositNN. CMake compiles it for every type: BITS, ES, OPTIMIZER_ES, MAKE
//
// There is no autograd, so the three ways back are written out. The gradient that the discriminator returns for its
// input is dropped when it learns (the detach() of the notebook), and goes on into the generator when that one learns.
//
// The sigmoid at the end of the discriminator and the cross entropy are one step here: its gradient is sigmoid(x) - t.
// Taken apart, as in the notebook, it is (p - t) / (p (1 - p)) times p (1 - p), the same number, but with 8 bits p
// soon is exactly 0 or 1 and nothing is left of it
#include <cstring>
#include <fstream>
#include "device/start.hpp"
#include "../nets/gan.hpp"
#include "gan.hpp"
#include "start_values.hpp"
#include "types.hpp"

namespace {
using T = Types<BITS, ES, OPTIMIZER_ES>;
using F = T::Forward;
using O = T::Optimizer;

class PositGan : public Gan {
public:
	PositGan(const GanOptions& o, device::Session& s) : session(s), scale_d(o.scale_d), scale_g(o.scale_g), generator(o.channels, o.nearest_tanh), discriminator(o.channels / 2),
		optimizer_g(begin(generator, o.seed), AdamOptions<O>(o.rate, o.beta1, 0.999, 1e-8)), optimizer_d(begin(discriminator, o.seed + 1), AdamOptions<O>(o.rate, o.beta1, 0.999, 1e-8)) {
		generator.train();
		discriminator.train();
	}

	Step step(const std::vector<float>& real, const std::vector<float>& noise) override {
		const std::size_t n = noise.size() / 100;
		Step r;
		optimizer_d.zero_grad();
		{
			const Loss loss(discriminator.forward(tensor(real, { n, 1, 28, 28 })), all(n, 1), Reduction::Mean);
			r.loss_d += loss.item();
			r.real = mean(loss);
			back(loss, scale_d);
		}
		const StdTensor<F> fake = generator.forward(tensor(noise, { n, 100, 1, 1 }));
		{
			const Loss loss(discriminator.forward(fake), all(n, 0), Reduction::Mean);
			r.loss_d += loss.item();
			r.fake = mean(loss);
			back(loss, scale_d);
		}
		optimizer_d.step(scale_d);

		optimizer_g.zero_grad();
		const Loss loss(discriminator.forward(fake), all(n, 1), Reduction::Mean);
		r.loss_g = loss.item();
		generator.backward(back(loss, scale_g));             // the gradients in the discriminator are cleared before it learns
		optimizer_g.step(scale_g);
		return r;
	}

	// with the statistics of the batch, like the notebook
	std::vector<float> generate(const std::vector<float>& noise) override {
		const StdTensor<F> x = generator.forward(tensor(noise, { noise.size() / 100, 100, 1, 1 }));
		std::vector<float> y(x.size());
		for (std::size_t i = 0; i < y.size(); ++i) y[i] = float(x[i]);
		return y;
	}

	std::uint64_t digest() override {
		std::uint64_t h = 14695981039346656037ull;
		for (auto* const parameters : { &generator.parameters(), &discriminator.parameters() }) for (auto const& p : *parameters) for (std::size_t i = 0; i < p.weight.size(); ++i) {
			const double x = p.weight[i].isnar() ? 1e300 : double(p.weight[i]);
			std::uint64_t bits;
			std::memcpy(&bits, &x, sizeof bits);
			h = (h ^ bits) * 1099511628211ull;
			h ^= h >> 29;
		}
		return h;
	}

	bool save(const std::string& name) override {
		std::ofstream f(name, std::ios::binary);
		for (auto* const parameters : { &generator.parameters(), &discriminator.parameters() }) for (auto& p : *parameters) p.weight.template write<O>(f);
		optimizer_g.write(f);
		optimizer_d.write(f);
		return bool(f.flush());
	}
	bool load(const std::string& name) override {
		std::ifstream f(name, std::ios::binary);
		for (auto* const parameters : { &generator.parameters(), &discriminator.parameters() }) for (auto& p : *parameters) { p.weight.template read<O>(f); p.update(); }
		optimizer_g.read(f);
		optimizer_d.read(f);
		return bool(f);
	}
	std::string where() const override { return std::to_string(parallel_threads()) + " threads" + (session.reports.empty() ? "" : " + " + session.tuning.card); }
	void report() const override { session.report(); }

private:
	using Loss = bce_with_logits_loss<F, T::Backward, double>;
	template<class Net> static std::vector<Parameter<O>>& begin(Net& net, unsigned seed) {
		auto& parameters = net.parameters();
		std::vector<std::vector<std::size_t>> shapes;
		for (auto const& p : parameters) shapes.push_back(p.weight.shape());
		const auto values = start_values(shapes, seed);
		std::size_t n = 0;
		for (auto& p : parameters) {
			for (std::size_t i = 0; i < p.weight.size(); ++i) p.weight[i] = O(values[n][i]);
			p.update();
			++n;
		}
		return parameters;
	}
	static StdTensor<F> tensor(const std::vector<float>& x, const std::vector<std::size_t>& shape) {
		StdTensor<F> t(shape);
		parallel_blocks(x.size(), 4096, 64, [&](std::size_t first, std::size_t end) { for (std::size_t i = first; i < end; ++i) t[i] = F(x[i]); });
		return t;
	}
	static StdTensor<F> all(std::size_t n, int value) {
		StdTensor<F> t({ n, 1, 1, 1 });
		t.set(F(value));
		return t;
	}
	static double mean(const Loss& loss) {
		double sum = 0;
		for (std::size_t i = 0; i < loss.probabilities().size(); ++i) sum += double(loss.probabilities()[i]);
		return sum / double(loss.probabilities().size());
	}
	StdTensor<T::Backward> back(Loss loss, double scale) {
		StdTensor<T::Backward> d = loss.derivative();
		if (scale != 1) d *= T::Backward(scale);
		return discriminator.backward(d);
	}

	device::Session& session;
	double scale_d, scale_g;
	Generator<T> generator;
	Discriminator<T> discriminator;
	Adam<O> optimizer_g, optimizer_d;
};
}

std::unique_ptr<Gan> MAKE(const GanOptions& o) { return std::make_unique<PositGan>(o, device::start<F, O>()); }
