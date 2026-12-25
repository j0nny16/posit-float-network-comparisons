#pragma once
// judge.hpp: measures generated images. The losses of a GAN do not say how good its images are
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

struct Images {
	std::vector<float> pixels;                           // from -1 to 1
	std::vector<unsigned short> label;
};

class Judge {
public:
	struct Verdict {
		double distance = 0;                             // Frechet distance to the test images in the properties that a classifier sees; 0 is best
		double sure = 0;                                 // how sure the classifier is of its answers, from 0.1 to 1
		double kinds = 0;                                // how many classes there are, by their entropy: 10 if all are equally frequent
	};
	virtual ~Judge() = default;
	virtual Verdict operator()(const std::vector<float>& pixels) = 0;
	virtual double accuracy() const = 0;                 // of the classifier
	virtual double real_distance() const = 0;            // of as many training images, which no GAN can expect to beat
};
std::unique_ptr<Judge> make_judge(const Images& train, const Images& test, const std::string& file);
