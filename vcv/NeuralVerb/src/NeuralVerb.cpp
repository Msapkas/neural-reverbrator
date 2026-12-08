#include <rack.hpp>

#include "nv_engine.hpp"

using namespace rack;

Plugin* pluginInstance;

// One knob per latent of the trained model.
static const int LATENT_KNOBS = 16;

// Panel layout in mm: a 4 x 4 grid of latent knobs, SCALE, then the jacks.
static Vec latentPos(int i) {
	return Vec(5.08f + 10.16f * (i % 4), 22.f + 16.f * (i / 4));
}
static const Vec SCALE_POS(20.32f, 90.f);
static const Vec INPUT_POS(10.16f, 111.f);
static const Vec OUTPUT_POS(30.48f, 111.f);

// Runs the autoencoder one frame at a time, which delays the audio by one frame
// (64 samples). Without weights (res/vae.nvw) it passes audio through.
struct NeuralVerb : Module {
	// Latent i is added to by knob LATENT_PARAM + i; SCALE multiplies them all.
	enum ParamId { ENUMS(LATENT_PARAM, LATENT_KNOBS), SCALE_PARAM, PARAMS_LEN };
	enum InputId { AUDIO_INPUT, INPUTS_LEN };
	enum OutputId { AUDIO_OUTPUT, OUTPUTS_LEN };

	nv::Vae vae;
	std::vector<float> frameIn, frameOut, scale, offset;
	int pos = 0;
	bool announced = false;

	NeuralVerb() {
		config(PARAMS_LEN, INPUTS_LEN, OUTPUTS_LEN, 0);
		// Numbered from 0, like the latentNN sample files.
		for (int i = 0; i < LATENT_KNOBS; i++)
			configParam(LATENT_PARAM + i, -3.f, 3.f, 0.f,
			            string::f("Latent %d offset", i));
		configParam(SCALE_PARAM, 0.f, 2.f, 1.f, "Latent scale");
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
			// The knobs are read once per frame.
			for (int i = 0; i < vae.latent(); i++) {
				scale[i] = params[SCALE_PARAM].getValue();
				offset[i] = i < LATENT_KNOBS
				            ? params[LATENT_PARAM + i].getValue() : 0.f;
			}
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

// The SVG renderer cannot draw text, so the labels are drawn here.
struct PanelLabels : TransparentWidget {
	void label(NVGcontext* vg, Vec mm, float above, const std::string& text) {
		Vec p = mm2px(Vec(mm.x, mm.y - above));
		nvgText(vg, p.x, p.y, text.c_str(), NULL);
	}

	void draw(const DrawArgs& args) override {
		std::shared_ptr<window::Font> font = APP->window->loadFont(
			asset::system("res/fonts/DejaVuSans.ttf"));
		if (!font)
			return;
		nvgFontFaceId(args.vg, font->handle);
		nvgFillColor(args.vg, nvgRGB(0xd8, 0xde, 0xe9));
		nvgTextAlign(args.vg, NVG_ALIGN_CENTER | NVG_ALIGN_MIDDLE);
		nvgFontSize(args.vg, 11.f);
		label(args.vg, Vec(20.32f, 8.f), 0.f, "NEURALVERB");
		nvgFontSize(args.vg, 9.f);
		for (int i = 0; i < LATENT_KNOBS; i++)
			label(args.vg, latentPos(i), 6.5f, string::f("%d", i));
		label(args.vg, SCALE_POS, 8.f, "SCALE");
		label(args.vg, INPUT_POS, 7.f, "IN");
		label(args.vg, OUTPUT_POS, 7.f, "OUT");
	}
};

struct NeuralVerbWidget : ModuleWidget {
	NeuralVerbWidget(NeuralVerb* module) {
		setModule(module);
		setPanel(createPanel(asset::plugin(pluginInstance, "res/NeuralVerb.svg")));

		PanelLabels* labels = new PanelLabels;
		labels->box.size = box.size;
		addChild(labels);

		for (int i = 0; i < LATENT_KNOBS; i++)
			addParam(createParamCentered<RoundSmallBlackKnob>(
				mm2px(latentPos(i)), module, NeuralVerb::LATENT_PARAM + i));
		addParam(createParamCentered<RoundBlackKnob>(
			mm2px(SCALE_POS), module, NeuralVerb::SCALE_PARAM));

		addInput(createInputCentered<PJ301MPort>(
			mm2px(INPUT_POS), module, NeuralVerb::AUDIO_INPUT));
		addOutput(createOutputCentered<PJ301MPort>(
			mm2px(OUTPUT_POS), module, NeuralVerb::AUDIO_OUTPUT));
	}
};

Model* modelNeuralVerb = createModel<NeuralVerb, NeuralVerbWidget>("NeuralVerb");

void init(Plugin* p) {
	pluginInstance = p;
	p->addModel(modelNeuralVerb);
}
