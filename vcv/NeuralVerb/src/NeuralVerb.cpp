#include <rack.hpp>

using namespace rack;

Plugin* pluginInstance;

// Pass-through placeholder: proves the toolchain before any inference code.
struct NeuralVerb : Module {
	enum InputId { AUDIO_INPUT, INPUTS_LEN };
	enum OutputId { AUDIO_OUTPUT, OUTPUTS_LEN };

	NeuralVerb() {
		config(0, INPUTS_LEN, OUTPUTS_LEN, 0);
		configInput(AUDIO_INPUT, "Audio");
		configOutput(AUDIO_OUTPUT, "Audio");
		configBypass(AUDIO_INPUT, AUDIO_OUTPUT);
	}

	void process(const ProcessArgs& args) override {
		// Rack audio is about +-5 V; the model will work in +-1.
		float x = inputs[AUDIO_INPUT].getVoltageSum() / 5.f;
		outputs[AUDIO_OUTPUT].setVoltage(x * 5.f);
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
