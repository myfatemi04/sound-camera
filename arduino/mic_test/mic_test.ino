const int NUM_MICS = 2;
const float PEAK_THRESHOLD = 800;
const float VALL_THRESHOLD = 200;
const int MIN_DELAY = 2000;

// Contains the decibel levels for each microphone
float values[NUM_MICS];
// Contains the most recent frame which heard a peak
long int most_recent_peak_start[NUM_MICS];
long int most_recent_peak_end[NUM_MICS];

long int frame = 0;

void setup() {
  // Initialize pinModes
  for (int i = 0; i < NUM_MICS; i++) {
    pinMode(A0 + i, INPUT);
  }

  // Initialize Serial output
  Serial.begin(9600);

  // Initialize arrays
  for (int i = 0; i < NUM_MICS; i++) {
    values[i] = 0;
    most_recent_peak_start[i] = 0;
    most_recent_peak_end[i] = 0;
  }
}

void read_microphone_values() {
  for (int i = 0; i < NUM_MICS; i++) {
    int pure_value = analogRead(A0 + i);
    // 512 is the center value
    long int value = pure_value - 512;
    // Find decibel level through power squared
    values[i] = (float) (value * value);
  }
}

void update_microphone_peaks() {
  for (int i = 0; i < NUM_MICS; i++) {
    bool in_peak = most_recent_peak_start[i] > most_recent_peak_end[i];
    // Check if the value is above the peak threshold
    if (values[i] > PEAK_THRESHOLD && ((frame - most_recent_peak_end[i]) > MIN_DELAY)) {
      // If we're not already in a peak...
      if (!in_peak) {
        most_recent_peak_start[i] = frame;
        Serial.print("begin: ");
        Serial.println(i);
//        Serial.print("New peak. (i, frame, value) = (");
//        Serial.print(i);
//        Serial.print(", ");
//        Serial.print(frame);
//        Serial.print(", ");
//        Serial.print(values[i]);
//        Serial.println(")");
      }
    } else if (values[i] < VALL_THRESHOLD && ((frame - most_recent_peak_start[i]) > MIN_DELAY)) {
      // If we shouldn't be in a peak anymore...
      if (in_peak) {
        most_recent_peak_end[i] = frame;
        Serial.print("end: ");
        Serial.println(i);
//        Serial.print("End peak. (i, frame, most_recent_peak_start, value) = (");
//        Serial.print(i);
//        Serial.print(", ");
//        Serial.print(frame);
//        Serial.print(", ");
//        Serial.print(most_recent_peak_start[i]);
//        Serial.print(", ");
//        Serial.print(values[i]);
//        Serial.println(")");
      }
    }
  }
}

const int DOA_WINDOW_SIZE = 100;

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

  Serial.print("sound: ");
  Serial.print(earliest_mic);
  Serial.print(" ");
  Serial.print(earliest_mic_frame);
  Serial.print(" ");
  Serial.print(earliest_permissible_peak_frame);
  Serial.println();
}

void loop() {
  // Increment the frame number.
  frame++;
  read_microphone_values();
  update_microphone_peaks();
  detect_direction_of_arrival();
}
