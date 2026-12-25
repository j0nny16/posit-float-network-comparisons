// gan_float.cpp: the same GAN with LibTorch, and a judge for the images: how far are they from real ones?
//
// float32 and bfloat16 compute everything in their own type, as in the thesis. float16 cannot: Adam's numbers are too
// small for it. So its weights and Adam are in float32 and the losses are scaled, which is how it is always used
//
// FLOAT_USE=cpu: on the processor, even if there is a card. FLOAT_USE=gpu: ends if LibTorch cannot use the card
#include <torch/torch.h>
#include "gan.hpp"
#include "judge.hpp"
#include "start_values.hpp"

namespace {
namespace nn = torch::nn;
using torch::Tensor;

nn::Sequential generator_net(int c) {
	return nn::Sequential(nn::ConvTranspose2d(nn::ConvTranspose2dOptions(100, c, 7)), nn::BatchNorm2d(c), nn::ReLU(), nn::ConvTranspose2d(nn::ConvTranspose2dOptions(c, c / 2, 4).stride(2).padding(1)), nn::BatchNorm2d(c / 2), nn::ReLU(),
		nn::ConvTranspose2d(nn::ConvTranspose2dOptions(c / 2, 1, 4).stride(2).padding(1)), nn::Tanh());
}
nn::Sequential discriminator_net(int c) {
	return nn::Sequential(nn::Conv2d(nn::Conv2dOptions(1, c, 4).stride(2).padding(1)), nn::LeakyReLU(nn::LeakyReLUOptions().negative_slope(0.2)), nn::Conv2d(nn::Conv2dOptions(c, 2 * c, 4).stride(2).padding(1)), nn::BatchNorm2d(2 * c),
		nn::LeakyReLU(nn::LeakyReLUOptions().negative_slope(0.2)), nn::Conv2d(nn::Conv2dOptions(2 * c, 1, 7)));
}

class FloatGan : public Gan {
public:
	explicit FloatGan(const GanOptions& o) : kind(o.type == "float32" ? torch::kFloat32 : o.type == "bfloat16" ? torch::kBFloat16 : torch::kFloat16), device(card() ? torch::kCUDA : torch::kCPU), mixed(kind == torch::kFloat16), generator(generator_net(int(o.channels))),
		discriminator(discriminator_net(int(o.channels / 2))), optimizer_g(begin(generator, o.seed), options(o)), optimizer_d(begin(discriminator, o.seed + 1), options(o)) {}
	std::string where() const override { return device.is_cuda() ? "LibTorch on the graphics card" : "LibTorch, " + std::to_string(torch::get_num_threads()) + " threads"; }

	Step step(const std::vector<float>& real, const std::vector<float>& noise) override {
		Step r;
		const auto loss_of = [&](const Tensor& x, float wanted) {              // in float32, as the thesis does it for bfloat16
			const Tensor y = x.to(torch::kFloat32);
			return nn::functional::binary_cross_entropy_with_logits(y, torch::full_like(y, wanted));
		};
		clear(discriminator);
		const Tensor on_real = discriminator->forward(tensor(real, { -1, 1, 28, 28 }));
		const Tensor loss_real = loss_of(on_real, 1);
		(loss_real * scale_d.now).backward();
		const Tensor fake = generator->forward(tensor(noise, { -1, 100, 1, 1 }));
		const Tensor on_fake = discriminator->forward(fake.detach());
		const Tensor loss_fake = loss_of(on_fake, 0);
		(loss_fake * scale_d.now).backward();
		learn(discriminator, optimizer_d, scale_d);
		clear(generator);
		const Tensor loss_g = loss_of(discriminator->forward(fake), 1);
		(loss_g * scale_g.now).backward();
		learn(generator, optimizer_g, scale_g);
		r.loss_d = loss_real.item<double>() + loss_fake.item<double>();
		r.loss_g = loss_g.item<double>();
		r.real = torch::sigmoid(on_real.detach().to(torch::kFloat32)).mean().item<double>();
		r.fake = torch::sigmoid(on_fake.detach().to(torch::kFloat32)).mean().item<double>();
		return r;
	}
	std::vector<float> generate(const std::vector<float>& noise) override {
		const torch::NoGradGuard none;
		const Tensor x = generator->forward(tensor(noise, { -1, 100, 1, 1 })).to(torch::kCPU, torch::kFloat32).contiguous();
		return std::vector<float>(x.data_ptr<float>(), x.data_ptr<float>() + x.numel());
	}
	std::uint64_t digest() override {
		std::uint64_t h = 14695981039346656037ull;
		for (const nn::Sequential& net : { generator, discriminator }) for (const Tensor& p : net->parameters()) {
			const Tensor x = p.detach().to(torch::kCPU, torch::kFloat32).contiguous();
			for (std::int64_t i = 0; i < x.numel(); ++i) {
				std::uint32_t bits;
				std::memcpy(&bits, x.data_ptr<float>() + i, sizeof bits);
				h = (h ^ bits) * 1099511628211ull;
				h ^= h >> 29;
			}
		}
		return h;
	}
	bool save(const std::string& name) override {
		torch::serialize::OutputArchive all, g, d, og, od;
		generator->save(g); discriminator->save(d); optimizer_g.save(og); optimizer_d.save(od);
		all.write("g", g); all.write("d", d); all.write("og", og); all.write("od", od);
		all.write("scales", torch::tensor({ scale_d.now, double(scale_d.good), scale_g.now, double(scale_g.good) }, torch::kFloat64));
		if (mixed) { int i = 0; for (const auto* const o : { &optimizer_g, &optimizer_d }) for (const Tensor& p : o->param_groups()[0].params()) all.write("master" + std::to_string(i++), p); }
		all.save_to(name);
		return true;
	}
	bool load(const std::string& name) override {
		torch::serialize::InputArchive all, g, d, og, od;
		all.load_from(name);
		all.read("g", g); all.read("d", d); all.read("og", og); all.read("od", od);
		generator->load(g); discriminator->load(d); optimizer_g.load(og); optimizer_d.load(od);
		Tensor scales;
		all.read("scales", scales);
		scale_d = { scales[0].item<double>(), int(scales[1].item<double>()) };
		scale_g = { scales[2].item<double>(), int(scales[3].item<double>()) };
		if (mixed) {
			const torch::NoGradGuard none;
			int i = 0;
			for (auto* const o : { &optimizer_g, &optimizer_d }) for (Tensor& p : o->param_groups()[0].params()) { Tensor x; all.read("master" + std::to_string(i++), x); p.copy_(x); }
		}
		return true;
	}

private:
	// The factor of the loss that keeps small gradients in the range of float16. Like the GradScaler of PyTorch: is a
	// gradient infinite, the step is left out and the factor halved; after 2000 good steps it doubles
	struct Scale { double now = 1; int good = 0; };
	static bool card() {
		const char* const use = std::getenv("FLOAT_USE");
		const std::string wish = use ? use : "auto";
		const bool there = wish != "cpu" && torch::cuda::is_available();
		if (wish == "gpu" && !there) { std::fprintf(stderr, "LibTorch cannot use a graphics card here\n"); std::exit(4); }
		return there;
	}
	static void clear(nn::Sequential& net) { for (Tensor& p : net->parameters()) p.mutable_grad().reset(); }
	void learn(nn::Sequential& net, torch::optim::Adam& optimizer, Scale& scale) {
		if (!mixed) { optimizer.step(); return; }
		const torch::NoGradGuard none;
		std::vector<Tensor>& master = optimizer.param_groups()[0].params();
		const std::vector<Tensor> own = net->parameters();
		bool finite = true;
		for (std::size_t i = 0; i < own.size(); ++i) {
			master[i].mutable_grad() = own[i].grad().to(torch::kFloat32).div(scale.now);
			finite = finite && torch::isfinite(master[i].grad()).all().item<bool>();
		}
		if (!finite) { scale.now /= 2; scale.good = 0; return; }
		optimizer.step();
		for (std::size_t i = 0; i < own.size(); ++i) own[i].detach().copy_(master[i]);
		if (++scale.good == 2000) { scale.now *= 2; scale.good = 0; }
	}
	static torch::optim::AdamOptions options(const GanOptions& o) { return torch::optim::AdamOptions(o.rate).betas({ o.beta1, 0.999 }).eps(1e-8); }
	std::vector<Tensor> begin(nn::Sequential& net, unsigned seed) {
		const torch::NoGradGuard none;
		std::vector<std::vector<std::int64_t>> shapes;
		for (const Tensor& p : net->parameters()) shapes.push_back(p.sizes().vec());
		const auto values = start_values(shapes, seed);
		std::size_t i = 0;
		for (Tensor& p : net->parameters()) { p.copy_(torch::tensor(values[i]).reshape(p.sizes())); ++i; }
		net->to(device, torch::kFloat32);
		std::vector<Tensor> learned;
		if (mixed) {
			for (const Tensor& p : net->parameters()) learned.push_back(p.detach().clone().set_requires_grad(true));
			scale_d.now = scale_g.now = 1024;
		}
		net->to(kind);
		return mixed ? learned : net->parameters();
	}
	Tensor tensor(const std::vector<float>& x, std::vector<std::int64_t> shape) const { return torch::tensor(x).reshape(shape).to(device, kind); }
	torch::Dtype kind;
	torch::Device device;
	bool mixed;
	Scale scale_d, scale_g;
	nn::Sequential generator, discriminator;
	torch::optim::Adam optimizer_g, optimizer_d;
};

// The classifier of the thesis in float32. What it computes before its last layer are 128 properties of an image
struct EyesImpl : nn::Module {
	EyesImpl() : conv1(nn::Conv2dOptions(1, 32, 3).padding(1)), conv2(nn::Conv2dOptions(32, 64, 3).padding(1)), fc1(3136, 128), fc2(128, 10) {
		register_module("conv1", conv1); register_module("conv2", conv2); register_module("fc1", fc1); register_module("fc2", fc2);
	}
	Tensor properties(Tensor x) {
		x = torch::max_pool2d(torch::relu(conv1(x)), 2, 2);
		x = torch::max_pool2d(torch::relu(conv2(x)), 2, 2);
		return torch::relu(fc1(x.flatten(1)));
	}
	nn::Conv2d conv1, conv2;
	nn::Linear fc1, fc2;
};
TORCH_MODULE(Eyes);

class TorchJudge : public Judge {
public:
	TorchJudge(const Images& train, const Images& test, const std::string& file) {
		torch::manual_seed(1);
		std::error_code none;
		if (std::filesystem::exists(file, none)) torch::load(eyes, file);
		else {
			std::printf("The judge learns to read first\n");
			torch::optim::Adam optimizer(eyes->parameters(), torch::optim::AdamOptions(1e-3));
			const Tensor x = images(train.pixels), y = torch::tensor(std::vector<std::int64_t>(train.label.begin(), train.label.end()));
			for (int epoch = 0; epoch < 3; ++epoch) for (const Tensor& i : torch::randperm(x.size(0)).split(128)) {
				optimizer.zero_grad();
				nn::functional::cross_entropy(eyes->fc2(eyes->properties(x.index_select(0, i))), y.index_select(0, i)).backward();
				optimizer.step();
			}
			torch::save(eyes, file + ".new");
			std::filesystem::rename(file + ".new", file);
		}
		const torch::NoGradGuard guard;
		const Tensor p = properties(images(test.pixels));
		correct = eyes->fc2(p).argmax(1).eq(torch::tensor(std::vector<std::int64_t>(test.label.begin(), test.label.end()))).to(torch::kFloat64).mean().item<double>();
		real = moments(p);
		best = distance(real, moments(properties(images(std::vector<float>(train.pixels.begin(), train.pixels.begin() + std::ptrdiff_t(test.pixels.size()))))));
	}
	Verdict operator()(const std::vector<float>& pixels) override {
		const torch::NoGradGuard guard;
		const Tensor p = properties(images(pixels)), chances = torch::softmax(eyes->fc2(p).to(torch::kFloat64), 1), mean = chances.mean(0);
		Verdict v;
		v.distance = distance(real, moments(p));
		v.sure = std::get<0>(chances.max(1)).mean().item<double>();
		v.kinds = std::exp(-(mean * (mean + 1e-12).log()).sum().item<double>());
		return v;
	}
	double accuracy() const override { return correct; }
	double real_distance() const override { return best; }

private:
	struct Moments { Tensor mean, covariance; };
	static Tensor images(const std::vector<float>& x) { return torch::tensor(x).reshape({ -1, 1, 28, 28 }); }
	Tensor properties(const Tensor& x) {
		std::vector<Tensor> parts;
		for (const Tensor& part : x.split(1000)) parts.push_back(eyes->properties(part));
		return torch::cat(parts);
	}
	static Moments moments(const Tensor& p) {
		const Tensor x = p.to(torch::kFloat64), mean = x.mean(0), y = x - mean;
		return { mean, y.t().mm(y) / double(x.size(0) - 1) };
	}
	// |m1 - m2|^2 + tr(C1 + C2 - 2 (C1^(1/2) C2 C1^(1/2))^(1/2)), as for the "FID", which takes other properties
	static double distance(const Moments& a, const Moments& b) {
		const auto [values, vectors] = torch::linalg_eigh(a.covariance);
		const Tensor root = vectors.mm(torch::diag(values.clamp_min(0).sqrt())).mm(vectors.t());
		const Tensor inner = root.mm(b.covariance).mm(root);
		const double cross = torch::linalg_eigvalsh((inner + inner.t()) / 2).clamp_min(0).sqrt().sum().item<double>();
		return (a.mean - b.mean).pow(2).sum().item<double>() + a.covariance.trace().item<double>() + b.covariance.trace().item<double>() - 2 * cross;
	}
	Eyes eyes;
	Moments real;
	double correct = 0, best = 0;
};
}

std::unique_ptr<Gan> make_gan_float(const GanOptions& o) { return std::make_unique<FloatGan>(o); }
std::unique_ptr<Judge> make_judge(const Images& train, const Images& test, const std::string& file) { return std::make_unique<TorchJudge>(train, test, file); }

bool float_card() {
	try {
		if (!torch::cuda::is_available()) { std::printf("LibTorch finds no graphics card\n"); return false; }
		for (const torch::Dtype t : { torch::kFloat32, torch::kBFloat16, torch::kFloat16 }) {
			const Tensor x = torch::ones({ 2, 3, 8, 8 }, torch::TensorOptions().device(torch::kCUDA).dtype(t)), w = torch::ones({ 4, 3, 3, 3 }, x.options());
			if (torch::conv2d(x, w).to(torch::kCPU, torch::kFloat32).sum().item<float>() != 7776) { std::printf("The graphics card computes wrong results with LibTorch\n"); return false; }
		}
		return true;
	}
	catch (const std::exception& e) { std::printf("LibTorch cannot use the graphics card: %.300s\n", e.what()); return false; }
}
