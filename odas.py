from typing import Literal, Union
import numpy as np
from scipy.io import wavfile

from av163 import AV163AnnotatedDataset, load_annotated_dataset_from_path

# ODAS configuration documentation
# https://github.com/introlab/odas/wiki/Configuration


def generate_output_config(format: Literal['json', 'undefined'], interface: Literal['terminal', 'server', 'blackhole']):
	"""
	Example:
	{
		format = "json";
		interface: {
			type = "socket";
			ip = "<IP>";
			port = 8080;
		}
	}

	Example 2:
	{
		format = "json";
		interface: {
			type = "terminal";
		}
	}
	"""

	return f"""{{
	format = "{format}";
	interface: {{
		type = "{interface}";
	}}
}}
"""


ip = '192.168.0.13'
def socket_output_config(port: int):
	return f"""{{
		format = "json";
		interface: {{
			type = "socket";
			ip = "{ip}";
		}}
	}}"""


def generate_sound_source_localization_config(
	output_format: Union[Literal['json']],
	output_interface: Union[Literal['file'], Literal['stdout'], Literal['server']]
):
	config = \
"""
# Sound Source Localization
ssl:
{
	nPots = 4;
	nMatches = 10;
	probMin = 0.5;
	nRefinedLevels = 1;
	interpRate = 4;

	# Number of scans: level is the resolution of the sphere
	# and delta is the size of the maximum sliding window
	# (delta = -1 means the size is automatically computed)
	scans = (
			{ level = 2; delta = -1; },
			{ level = 4; delta = -1; }
	);

	# Output to export potential sources
	potential: %s;
}""" % generate_output_config(output_format, output_interface)

	return config

def generate_sound_source_tracking_config(
	output_format: Union[Literal['json'], Literal['undefined']],
	output_interface: Union[Literal['file'], Literal['stdout'], Literal['server'], Literal['blackhole']],
	mode: Union[Literal['kalman'], Literal['dynamic']] = 'kalman'
):
	config = \
f"""
# Sound Source Tracking

sst:
{{
	# Mode is either "kalman" or "particle"

	mode = "{mode}";

	# Add is either "static" or "dynamic"

	add = "dynamic";    

	# Parameters used by both the Kalman and particle filter

	active = (
		{{ weight = 1.0; mu = 0.4; sigma2 = 0.0025 }}
	);

	inactive = (
		{{ weight = 1.0; mu = 0.25; sigma2 = 0.0025 }}
	);

	sigmaR2_prob = 0.0025;
	sigmaR2_active = 0.0225;
	sigmaR2_target = 0.0025;
	Pfalse = 0.1;
	Pnew = 0.1;
	Ptrack = 0.8;

	theta_new = 0.9;
	N_prob = 5;
	theta_prob = 0.8;
	N_inactive = ( 250, 250, 250, 250 );
	theta_inactive = 0.9;

	# Parameters used by the Kalman filter only

	kalman: {{
		sigmaQ = 0.001;
	}};
	
	# Parameters used by the particle filter only

	particle: {{
		nParticles = 1000;
		st_alpha = 2.0;
		st_beta = 0.04;
		st_ratio = 0.5;
		ve_alpha = 0.05;
		ve_beta = 0.2;
		ve_ratio = 0.3;
		ac_alpha = 0.5;
		ac_beta = 0.2;
		ac_ratio = 0.2;
		Nmin = 0.7;
	}};

	target: ();

	# Output to export tracked sources
	tracked: {generate_output_config(output_format, output_interface)};
}}
"""

	return config

def generate_sss_config():
	return """
	sss:
{
	
	# Mode is either "dds", "dgss" or "dmvdr"

	mode_sep = "dds";
	mode_pf = "ss";

	gain_sep = 1.0;
	gain_pf = 10.0;

	dds: {
	};

	dgss: {
		mu = 0.01;
		lambda = 0.5;
	};

	dmvdr: {
	};

	ms: {
		alphaPmin = 0.07;
		eta = 0.5;
		alphaZ = 0.8;
		thetaWin = 0.3;
		alphaWin = 0.3;
		maxAbsenceProb = 0.9;
		Gmin = 0.01;
		winSizeLocal = 3;
		winSizeGlobal = 23;
		winSizeFrame = 256;
	};

	ss: {
		Gmin = 0.01;
		Gmid = 0.5;
		Gslope = 10.0;
	}

	separated: {
		fS = 16000;
		hopSize = 128;
		nBits = 16;

		interface: {
			type = "blackhole";
		}
	};

	postfiltered: {
		fS = 16000;
		hopSize = 128;
		nBits = 16;
		gain = 10.0;

		interface: {
			type = "blackhole";
		}
	};

};"""

def generate_classify_config():
	return """
classify:
{
	frameSize = 4096;
	winSize = 3;
	tauMin = 88;
	tauMax = 551;
	deltaTauMax = 20;
	alpha = 0.3;
	gamma = 0.05;
	phiMin = 0.5;
	r0 = 0.2;    

	category: {
		format = "undefined";

		interface: {
			type = "blackhole";
		}
	}
}	
"""

def generate_mic_config(mic_index: int):
	# Here, mu is the position of the microphone on the array
	# I don't know what sigma2 is
	# Direction is the angle of the microphone
	# I don't know what angle is

	angle = np.pi * (-1 + 2 * (mic_index % 8) / 8)
	x = 0.1 * np.cos(angle)
	y = 0.1 * np.sin(angle) # offset by either +0.4 or -0.4
	z = 0

	return f"""
# Microphone {mic_index}
{{
	mu = ( {x:+.3f}, {y:+.3f}, {z:+.3f} ); 
	sigma2 = ( +0.000, +0.000, +0.000, +0.000, +0.000, +0.000, +0.000, +0.000, +0.000 );
	direction = ( +0.000, +0.000, +1.000 );
	angle = ( 80.0, 100.0 );
}}"""


def generate_odas_config_from_av163(dataset: AV163AnnotatedDataset, dataset_label: str, gain=0.0):
	"""
	Generates an ODAS config file from an AV163 dataset.
	"""
	combined_file_path = f"{dataset_label}_combined.wav"

	_, frames = dataset.microphone_arrays_data[0].read_frames()
	frames: np.ndarray = frames.reshape(frames.shape[1], frames.shape[0])
	frames *= (10 ** gain)
	wavfile.write(combined_file_path, 16000, frames)

	number_of_mics = frames.shape[1]

	raw_config = f"""
raw: {{
	fS = {16000};
	hopSize = 512;
	nBits = 16;
	nChannels = {number_of_mics};

	interface: {{
			type = "file";
			path = "{combined_file_path}";
	}}
}}
	"""

	map_config = f"""
mapping: {{
	map: ({', '.join(map(str, range(1, number_of_mics + 1)))});
}}
"""

	general_config_mics = ', '.join(map(generate_mic_config, range(number_of_mics)))

	general_config = f"""
general: {{
	epsilon = 1E-20;

	size: 
	{{
		hopSize = 128;
		frameSize = 256;
	}};
	
	samplerate:
	{{
		mu = 16000;
		sigma2 = 0.01;
	}};

	speedofsound:
	{{
		mu = 343.0;
		sigma2 = 25.0;
	}};

	mics = (
		{general_config_mics}
	);

	# Spatial filters to include only a range of direction if required
	# (may be useful to remove false detections from the floor, or
	# limit the space search to a restricted region)
	spatialfilters = (
		{{
			direction = ( +0.000, +0.000, +1.000 );
			angle = (80.0, 90.0);
		}}
	); 

	nThetas = 181;
	gainMin = 0.25;
}}
"""

	ssl_config = generate_sound_source_localization_config('json', 'terminal')
	
	sne_config = \
f"""
sne:
{{
	b = 3;
	alphaS = 0.1;
	L = 150;
	delta = 3.0;
	alphaD = 0.1;
}}
"""

	sst_config = generate_sound_source_tracking_config('undefined', 'blackhole')

	sss_config = generate_sss_config()

	classify_config = generate_classify_config()

	return f"""
{raw_config}

{map_config}

{general_config}

{sne_config}

{ssl_config}

{sst_config}

{sss_config}

{classify_config}
"""

subdirectory = 'seq03-1p-0000'
ds = load_annotated_dataset_from_path('av163_annotated/' + subdirectory, subdirectory)
cfg = generate_odas_config_from_av163(ds, 'combined', gain=10.0)

# with open("seq01-1p-0000.cfg", "w") as f:
# 	f.write(cfg)
