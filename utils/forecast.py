import numpy as np

def forecast_next_days(model, last_sequence, n_days):

    future_temp = []
    future_rain = []
    future_rainfall = []

    seq = last_sequence.copy()

    for _ in range(n_days):

        pred = model.predict(seq.reshape(1, *seq.shape))

        temp = pred[0][0][0]
        rain = int(pred[1][0][0] > 0.5)
        rainfall = pred[2][0][0]

        future_temp.append(temp)
        future_rain.append(rain)
        future_rainfall.append(rainfall)

        # shift sequence
        seq = np.roll(seq, -1, axis=0)
        seq[-1] = seq[-2]
        seq[-1][0] = temp

    return future_temp, future_rain, future_rainfall