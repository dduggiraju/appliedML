import tensorflow as tf
import keras
from keras import models, layers
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

gamesDF = pd.read_csv("https://github.com/bgweber/Twitch/raw/master/Recommendations/games-expand.csv")
## Code must be executable
x_train, x_test, y_train, y_test = train_test_split(
  gamesDF.drop(['label'], axis=1),gamesDF['label'],test_size=0.3)

# define the network structure 
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(64, activation='relu', input_shape=(10,)))
model.add(tf.keras.layers.Dropout(0.1))
model.add(tf.keras.layers.Dense(64, activation='relu'))
model.add(tf.keras.layers.Dense(1, activation='sigmoid'))

# compile and fit the model    
model.compile(optimizer='adam',
                 loss='binary_crossentropy', metrics=[tf.keras.metrics.AUC()])
history = model.fit(x_train, y_train, epochs=100, batch_size=100, 
                 validation_split = .2, verbose=0)

loss = history.history['auc']
val_loss = history.history['val_auc']
epochs = range(1, len(loss) + 1)

plt.figure(figsize=(10,6) )
plt.plot(epochs, loss, 'bo', label='Training AUC')
plt.plot(epochs, val_loss, 'b', label='Validation AUC')
plt.legend()
plt.show()

results = model.evaluate(x_test, y_test, verbose = 0)
print("ROC: " + str(results[1]))