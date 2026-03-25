import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler

# Column names
cols = ("fLength","fWidth","fSize","fConc","fConc1","fAsym",
        "fM3Long","fM3Trans","fAlpa","fDist","Class")

# Load dataset
df = pd.read_csv(r'D:\welcome\KNN_project\magic04.data', names=cols)

# Convert Class: 'g' → 1, 'h' → 0
df['Class'] = (df['Class'] == 'g').astype(int)

# # Plot histograms
for label in cols[:-1]:
    plt.hist(df[df['Class']==1][label], color='blue', label='gamma',
             alpha=0.7, density=True)
    plt.hist(df[df['Class']==0][label], color='red', label='hadron',
             alpha=0.7, density=True)
    plt.title(label)
    plt.ylabel('Probability')
    plt.xlabel(label)
    plt.legend()
    plt.show()

# Shuffle and split into Train, Validation, Test
df_shuffled = df.sample(frac=1, random_state=42)
train = df_shuffled.iloc[:int(0.6*len(df))]
valid = df_shuffled.iloc[int(0.6*len(df)):int(0.8*len(df))]
test  = df_shuffled.iloc[int(0.8*len(df)):]

# Scaling + Oversampling function
def scale_dataset(dataframe, oversample=False):
    X = dataframe.iloc[:, :-1].values   # features
    y = dataframe.iloc[:, -1].values    # target

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    if oversample:
        ros = RandomOverSampler(random_state=42)
        X, y = ros.fit_resample(X, y)

    data = np.hstack((X, np.reshape(y, (-1, 1))))
    return data, X, y

# Apply scaling + oversampling
train_data, x_train, y_train = scale_dataset(train, oversample=True)
valid_data, x_valid, y_valid = scale_dataset(valid,oversample =False)
test_data, x_test, y_test = scale_dataset(test,oversample=False)

print("Train shape:", train_data.shape)
print("Validation shape:", valid_data.shape)
print("Test shape:", test_data.shape)






# KNN Model

from  sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
knn_model = KNeighborsClassifier(n_neighbors=1)
knn_model.fit(x_train,y_train)


y_pred = knn_model.predict(x_test)
print(classification_report(y_test , y_pred))


# Naive Baye's Model

from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model = nb_model.fit(x_train,y_train)
y_pred = nb_model.predict(x_test)
print(classification_report(y_test , y_pred))


# Log Reg Model


from sklearn.linear_model import LogisticRegression

lg_model = LogisticRegression()
lg_model = lg_model.fit(x_train,y_train)
y_pred = lg_model.predict(x_test)
print(classification_report(y_test , y_pred))


# SVM Model 


from sklearn.svm import SVC
  
svm_model = SVC()
svm_model = svm_model.fit(x_train,y_train)
y_pred = svm_model.predict(x_test)
print(classification_report(y_test , y_pred))


