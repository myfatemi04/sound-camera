const int NUM_MICS = 3;
const float PEAK_THRESHOLD = 200;
const float VALL_THRESHOLD = 100;
const int MIN_DELAY = 1000;
const int DOA_WINDOW_SIZE = 10;

// Contains the decibel levels for each microphone
int signals[NUM_MICS];
int prev_signals[NUM_MICS];
// Contains the most recent frame which heard a peak
long int most_recent_peak_start[NUM_MICS];
long int most_recent_peak_end[NUM_MICS];

long int frame = 0;

// Display when a sound comes from a certain direction
int LED_intensities[NUM_MICS];
int max_LED_intensity = 2560;

bool USE_SERIAL = false;

// LED pins for pwm output
const int continuous_LED_pins[6] = {
  3, 5, 6,
  9, 10, 11
};

void setup() {  
  // Initialize Serial output
  if (USE_SERIAL)
  Serial.begin(9600);

  // Initialize arrays, pins
  for (int i = 0; i < NUM_MICS; i++) {
    pinMode(A0 + i, INPUT);
    pinMode(continuous_LED_pins[i], OUTPUT);
    signals[i] = 0;
    prev_signals[i] = 0;
    most_recent_peak_start[i] = 0;
    most_recent_peak_end[i] = 0;
    LED_intensities[i] = 0;
  }
}

void read_microphone_values() {
  for (int i = 0; i < NUM_MICS; i++) {
    int pure_value = analogRead(A0 + i);
    prev_signals[i] = signals[i];
    signals[i] = pure_value;
  }
}

void update_microphone_peaks() {
  for (int i = 0; i < NUM_MICS; i++) {
    bool in_peak = most_recent_peak_start[i] > most_recent_peak_end[i];
    int val = abs(signals[i] - prev_signals[i]);
    // Check if the value is above the peak threshold
    if (val > PEAK_THRESHOLD && ((frame - most_recent_peak_end[i]) > MIN_DELAY)) {
      // If we're not already in a peak...
      if (!in_peak) {
        most_recent_peak_start[i] = frame;
        if (USE_SERIAL) {
          Serial.print("begin: ");
          Serial.println(i);
        }
      }
    } else if (val < VALL_THRESHOLD && ((frame - most_recent_peak_start[i]) > MIN_DELAY)) {
      // If we shouldn't be in a peak anymore...
      if (in_peak) {
        most_recent_peak_end[i] = frame;
        if (USE_SERIAL) {
          Serial.print("end: ");
          Serial.println(i);
        }
      }
    }
  }
}

void detect_direction_of_arrival() {
  int is_peak = 0;
  long int earliest_permissible_peak_frame = frame - DOA_WINDOW_SIZE;
  for (int i = 0; i < NUM_MICS; i++) {
    // Check that all the microphones peaked within the last DOA_WINDOW_SIZE frames
    // and that at least one microphone peaked this frame
    if (most_recent_peak_start[i] == frame) {
      is_peak = 1;
    } else if (most_recent_peak_start[i] < earliest_permissible_peak_frame) {
      // Not all microphones have peaked
      return;
    }
  }

  // No new peaks
  if (!is_peak) {
    return;
  }

  int earliest_mic = 0;
  long int earliest_mic_frame = most_recent_peak_start[0];
  for (int i = 0; i < NUM_MICS; i++) {
    // Determine which microphone had the lowest delay
    if (most_recent_peak_start[i] < earliest_mic_frame) {
      earliest_mic_frame = most_recent_peak_start[i];
      earliest_mic = i;
    }
  }

  if (USE_SERIAL) {
    Serial.print("sound: ");
    Serial.print(earliest_mic);
    Serial.print(" ");
    Serial.print(earliest_mic_frame);
    Serial.print(" ");
    Serial.print(earliest_permissible_peak_frame);
    Serial.println();
  }

  LED_intensities[earliest_mic] = max_LED_intensity;
}

/*
Fades away LEDs after sounds are detected, updates the output from analogwrites
*/
void update_leds() {
  for (int i = 0; i < NUM_MICS; i++) {
    int pin = continuous_LED_pins[i];
    if (LED_intensities[i] > 0) {
      analogWrite(pin, LED_intensities[i] * 256 / max_LED_intensity);
      LED_intensities[i]--;
    } else {
      analogWrite(pin, 0);
    }
  }
}

void loop() {
  // Increment the frame number.
  frame++;
  read_microphone_values();
  update_microphone_peaks();
  detect_direction_of_arrival();
  update_leds();
}
