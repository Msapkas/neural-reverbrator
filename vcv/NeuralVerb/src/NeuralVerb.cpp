#include <rack.hpp>

#include "nv_engine.hpp"

using namespace rack;

Plugin* pluginInstance;

// Runs the autoencoder one frame at a time, which delays the audio by one frame
// (64 samples). Without weights (res/vae.nvw) it passes audio through.
struct NeuralVerb : Module {
	enum InputId { AUDIO_INPUT, INPUTS_LEN };
	enum OutputId { AUDIO_OUTPUT, OUTPUTS_LEN };

	nv::Vae vae;
	std::vector<float> frameIn, frameOut, scale, offset;
	int pos = 0;
	bool announced = false;

	NeuralVerb() {
		config(0, INPUTS_LEN, OUTPUTS_LEN, 0);
		configInput(AUDIO_INPUT, "Audio");
		configOutput(AUDIO_OUTPUT, "Audio");
		configBypass(AUDIO_INPUT, AUDIO_OUTPUT);
		loadWeights(asset::plugin(pluginInstance, "res/vae.nvw"));
	}

	void loadWeights(const std::string& path) {
		try {
			std::vector<uint8_t> data = system::readFile(path);
			if (!vae.load(data.data(), data.size())) {
				WARN("NeuralVerb: %s is not a valid weight file", path.c_str());
				return;
			}
		}
		catch (std::exception& e) {
			WARN("NeuralVerb: no weights, passing audio through (%s)", e.what());
			return;
		}
		frameIn.assign(vae.hop(), 0.f);
		frameOut.assign(vae.hop(), 0.f);
		// Latent controls: neutral until the module gets knobs.
		scale.assign(vae.latent(), 1.f);
		offset.assign(vae.latent(), 0.f);
	}

	void clearState() {
		vae.reset();
		std::fill(frameIn.begin(), frameIn.end(), 0.f);
		std::fill(frameOut.begin(), frameOut.end(), 0.f);
		pos = 0;
	}

	void onReset(const ResetEvent& e) override {
		Module::onReset(e);
		clearState();
	}

	void onSampleRateChange(const SampleRateChangeEvent& e) override {
		if (std::fabs(e.sampleRate - 48000.f) > 1.f)
			WARN("NeuralVerb is trained at 48 kHz, engine runs at %g Hz",
			     e.sampleRate);
	}

	void process(const ProcessArgs& args) override {
		if (!outputs[AUDIO_OUTPUT].isConnected())
			return;
		// Rack audio is about +-5 V; the model works in +-1.
		float x = inputs[AUDIO_INPUT].getVoltageSum() / 5.f;
		if (!vae.loaded()) {
			outputs[AUDIO_OUTPUT].setVoltage(x * 5.f);
			return;
		}
		outputs[AUDIO_OUTPUT].setVoltage(frameOut[pos] * 5.f);
		// A NaN from upstream would stay in the recurrent state for ever.
		frameIn[pos] = std::isfinite(x) ? clamp(x, -4.f, 4.f) : 0.f;
		if (++pos == vae.hop()) {
			vae.process(frameIn.data(), frameOut.data(), scale.data(),
			            offset.data());
			pos = 0;
			if (!announced) {
				announced = true;
				INFO("NeuralVerb: inference running");
			}
		}
	}
};

struct NeuralVerbWidget : ModuleWidget {
	NeuralVerbWidget(NeuralVerb* module) {
		setModule(module);
		setPanel(createPanel(asset::plugin(pluginInstance, "res/NeuralVerb.svg")));

		addInput(createInputCentered<PJ301MPort>(
			mm2px(Vec(10.16, 90.0)), module, NeuralVerb::AUDIO_INPUT));
		addOutput(createOutputCentered<PJ301MPort>(
			mm2px(Vec(10.16, 110.0)), module, NeuralVerb::AUDIO_OUTPUT));
	}
};

Model* modelNeuralVerb = createModel<NeuralVerb, NeuralVerbWidget>("NeuralVerb");

void init(Plugin* p) {
	pluginInstance = p;
	p->addModel(modelNeuralVerb);
}
