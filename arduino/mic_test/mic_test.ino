const int DOA_WINDOW_SIZE = 10;
const int NUM_MICS = 3;
const int NUM_MIC_PAIRS = 2;
// Microphone pairs to use in cross-correlation
const int MIC_PAIRS[NUM_MIC_PAIRS][2] = {
    {0, 1},
    {0, 2}};
// Calculates a "sliding dot product"
int XCORR_WINDOW[NUM_MIC_PAIRS][DOA_WINDOW_SIZE];
const float PEAK_THRESHOLD = 200;
const float VALL_THRESHOLD = 100;
const int MIN_DELAY = 1000;

// Contains the decibel levels for each microphone
int signals[NUM_MICS][DOA_WINDOW_SIZE];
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
    9, 10, 11};

void setup()
{
  // Initialize Serial output
  if (USE_SERIAL)
    Serial.begin(9600);

  // Initialize arrays, pins
  for (int i = 0; i < NUM_MICS; i++)
  {
    pinMode(A0 + i, INPUT);
    pinMode(continuous_LED_pins[i], OUTPUT);
    for (int j = 0; j < DOA_WINDOW_SIZE; j++)
    {
      signals[i][j] = 0;
    }
    most_recent_peak_start[i] = 0;
    most_recent_peak_end[i] = 0;
    LED_intensities[i] = 0;
  }
}

void read_microphone_values()
{
  for (int i = 0; i < NUM_MICS; i++)
  {
    int pure_value = analogRead(A0 + i);
    signals[i][frame % DOA_WINDOW_SIZE] = pure_value;
  }
}

int get_prev_frame_index()
{
  return (frame + DOA_WINDOW_SIZE - 1) % DOA_WINDOW_SIZE;
}

void calculate_xcorr_window()
{
  int prev_frame_index = get_prev_frame_index();
  int curr_frame_index = frame % DOA_WINDOW_SIZE;
  for (int i = 0; i < NUM_MIC_PAIRS; i++)
  {
    int a = MIC_PAIRS[i][0];
    int b = MIC_PAIRS[i][1];
    int prev_frame_signal_1 = signals[a][prev_frame_index];
    int prev_frame_signal_2 = signals[b][prev_frame_index];
    int curr_frame_signal_1 = signals[a][curr_frame_index];
    int curr_frame_signal_2 = signals[b][curr_frame_index];
    int xcorr_value = prev_frame_signal_1 * prev_frame_signal_2 +
                      curr_frame_signal_1 * curr_frame_signal_2;
    XCORR_WINDOW[i][frame % DOA_WINDOW_SIZE] = xcorr_value;
  }
}

/*
Finds the shift that produces the highest correlation between the two signals
*/
int get_shift(int reference_signal, int comparison_signal)
{
  int max_xcorr_offset = 0;
  long int max_xcorr_value = 0;
  int window_center = frame - DOA_WINDOW_SIZE / 2;
  for (int offset = -DOA_WINDOW_SIZE / 2; offset < DOA_WINDOW_SIZE / 2; offset++)
  {
    // Start at the middle of the window
    // Always ensure that the indices are positive
    int reference_signal_start_index = (window_center + DOA_WINDOW_SIZE) % DOA_WINDOW_SIZE;
    int comparison_signal_start_index = (window_center + offset + DOA_WINDOW_SIZE) % DOA_WINDOW_SIZE;
    long int xcorr_value = calculate_xcorr(
        reference_signal,
        comparison_signal,
        reference_signal_start_index,
        comparison_signal_start_index,
        DOA_WINDOW_SIZE / 2);

    if (xcorr_value > max_xcorr_value)
    {
      max_xcorr_value = xcorr_value;
      max_xcorr_offset = offset;
    }
  }
  return max_xcorr_offset;
}

/*
Calculates the cross correlation between two signals
*/
long int calculate_xcorr(int a, int b, int a_start, int b_start, int length)
{
  long int xcorr = 0;
  for (int i = 0; i < length; i++)
  {
    int a_index = (a_start + i) % DOA_WINDOW_SIZE;
    int b_index = (b_start + i) % DOA_WINDOW_SIZE;
    xcorr += signals[a][a_index] * signals[b][b_index];
  }
  return xcorr;
}

void update_microphone_peaks()
{
  int prev_frame = get_prev_frame_index();
  for (int i = 0; i < NUM_MICS; i++)
  {
    bool in_peak = most_recent_peak_start[i] > most_recent_peak_end[i];
    int val = abs(signals[i][frame] - signals[i][prev_frame]);
    // Check if the value is above the peak threshold
    if (val > PEAK_THRESHOLD && ((frame - most_recent_peak_end[i]) > MIN_DELAY))
    {
      // If we're not already in a peak...
      if (!in_peak)
      {
        most_recent_peak_start[i] = frame;
        if (USE_SERIAL)
        {
          Serial.print("begin: ");
          Serial.println(i);
        }
      }
    }
    else if (val < VALL_THRESHOLD && ((frame - most_recent_peak_start[i]) > MIN_DELAY))
    {
      // If we shouldn't be in a peak anymore...
      if (in_peak)
      {
        most_recent_peak_end[i] = frame;
        if (USE_SERIAL)
        {
          Serial.print("end: ");
          Serial.println(i);
        }
      }
    }
  }
}

void detect_direction_of_arrival()
{
  int is_peak = 0;
  long int earliest_permissible_peak_frame = frame - DOA_WINDOW_SIZE;
  for (int i = 0; i < NUM_MICS; i++)
  {
    // Check that all the microphones peaked within the last DOA_WINDOW_SIZE frames
    // and that at least one microphone peaked this frame
    if (most_recent_peak_start[i] == frame)
    {
      is_peak = 1;
    }
    else if (most_recent_peak_start[i] < earliest_permissible_peak_frame)
    {
      // Not all microphones have peaked
      return;
    }
  }

  // No new peaks
  if (!is_peak)
  {
    return;
  }

  int earliest_mic = 0;
  long int earliest_mic_frame = most_recent_peak_start[0];
  for (int i = 0; i < NUM_MICS; i++)
  {
    // Determine which microphone had the lowest delay
    if (most_recent_peak_start[i] < earliest_mic_frame)
    {
      earliest_mic_frame = most_recent_peak_start[i];
      earliest_mic = i;
    }
  }

  if (USE_SERIAL)
  {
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
void update_leds()
{
  for (int i = 0; i < NUM_MICS; i++)
  {
    int pin = continuous_LED_pins[i];
    if (LED_intensities[i] > 0)
    {
      analogWrite(pin, LED_intensities[i] * 256 / max_LED_intensity);
      LED_intensities[i]--;
    }
    else
    {
      analogWrite(pin, 0);
    }
  }
}

void loop()
{
  // Increment the frame number.
  frame++;
  read_microphone_values();
  update_microphone_peaks();
  detect_direction_of_arrival();
  update_leds();
}
