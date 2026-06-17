import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import ADASYN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, recall_score
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score

from sklearn.model_selection import GridSearchCV
data= pd.read_csv("UCI_Credit_Card.csv")
# print(data.dtypes)
# print(data["MARRIAGE"].unique())
    # print(data["EDUCATION"].unique())
# columns = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
# for col in columns:
#     print(col)
#     print(data[col].unique())
#     print()
# print(data.info())
def statitics():
    print("Data_shape:")
    print(data.shape)
    print("Data_head:")
    print(data.head())
    print("Data_info:")
    print(data.info())
    print("Data_dtypes:")
    print(data.dtypes)
    print("Data_describe:")
    print(data.describe())
    print("Check_data_miss:")
    print(data.isnull().sum())
    print("Data distribution statistics:")
    # print(data["default.payment.next.month"].nunique())
    print(data["default.payment.next.month"].value_counts())
    print(data["SEX"].value_counts())
    # print(data["EDUCATION"].nunique())
    print(data["EDUCATION"].value_counts())
    # print(data["MARRIAGE"].nunique())
    print(data["MARRIAGE"].value_counts())

# statitics()

def display_1():
    columns = ['MARRIAGE', 'SEX','EDUCATION']
    for col in columns:
        counts = data[col].value_counts()
        plt.figure(figsize=(6,4))
        plt.bar(counts.index.astype(str), counts.values)
        plt.title(f'{col} Distribution')
        plt.xlabel(col)
        plt.ylabel('Count')
        plt.show()
# display_1()
def display_5():
    plt.figure(figsize=(9, 6))
    # plt.subplot(2, 3)
    plt.hist(data["AGE"], bins=50)
    plt.title("AGE")
    plt.tight_layout()
    plt.ylabel('Count')
    plt.show()
# display_5()
def display_new():
    plt.figure(figsize=(9, 6))
    # plt.subplot(2, 3)
    plt.hist(data["LIMIT_BAL"], bins=50)
    plt.title("LIMIT_BAL")
    plt.tight_layout()
    plt.ylabel('Count')
    plt.show()
# display_new()
def display_2():
    columns = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
    for col in columns:
        counts = data[col].value_counts()
        plt.figure(figsize=(6,4))
        plt.bar(counts.index.astype(str), counts.values)
        plt.title(f'{col} Distribution')
        plt.xlabel(col)
        plt.ylabel('Count')
        plt.show()
# display_2()

# def display_3():
#     cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
#             'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
#     plt.figure(figsize=(12, 8))
#     for i, col in enumerate(cols, 1):
#         plt.subplot(2, 3, i)
#         plt.hist(data[col], bins=50)
#         plt.title(col)
#     plt.tight_layout()
#     plt.show()
# display_3()
def display_3():
    cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
            'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']

    for col in cols:
        plt.figure(figsize=(6, 4))
        plt.hist(data[col], bins=50)
        plt.title(f'{col} Distribution')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.show()
# display_3()
def display_4():
    cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

    for col in cols:
        plt.figure(figsize=(6, 4))
        plt.hist(data[col], bins=50)
        plt.title(f'{col} Distribution')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.show()
# display_4()

def display_6():
    plt.figure(figsize=(10,6))
    corr = data.corr(numeric_only=True)
    sns.heatmap(
        corr,
        cmap='coolwarm',
        center=0,
        linewidths=0.3
    )
    plt.title('Correlation Heatmap')
    plt.show()
# display_6()

data=data.drop(["SEX","ID"],axis=1)
def split_data():
        target="default.payment.next.month"
        x = data.drop([target], axis=1)
        y=data[target]
        x_train,x_test,y_train,y_test=train_test_split(x,y ,train_size=0.8,random_state=42)
        return x_train,x_test,y_train,y_test

x_train,x_test ,y_train,y_test= split_data()
# print("x_train:",x_train.shape)
# print("y_train",y_train.shape)
# print("x_test:",x_test.shape)
# print("y_test:",y_test.shape)
# print(y_train.shape)
# print(y_train.value_counts())
def feature_engineer_age(age):
    if age < 30:
        return 0
    elif age < 45:
        return 1
    elif age < 60:
        return 2
    else:
        return 1
x_train['new_age'] = x_train['AGE'].apply(feature_engineer_age)
x_test['new_age'] = x_test['AGE'].apply(feature_engineer_age)
x_train=x_train.drop('AGE',axis=1)
x_test=x_test.drop("AGE",axis=1)

#

def feature_engineer_education(education):
    if education==4:
        return 4
    elif education==5:
        return 4
    elif education==6:
        return 4
    elif education==0:
        return 4
    else:
        return education
x_train["new_education"]=x_train['EDUCATION'].apply(feature_engineer_education)
x_test["new_education"]=x_test['EDUCATION'].apply(feature_engineer_education)
x_train=x_train.drop("EDUCATION",axis=1)
x_test=x_test.drop("EDUCATION",axis=1)

def feature_engineer_marriage(marriage):
    if marriage==3:
        return 0
    else:
        return marriage
x_train["new_marriage"]=x_train['MARRIAGE'].apply(feature_engineer_marriage)
x_test["new_marriage"]=x_test['MARRIAGE'].apply(feature_engineer_marriage)
x_train=x_train.drop("MARRIAGE",axis=1)
x_test=x_test.drop("MARRIAGE",axis=1)

def create_utilization(df):
    df = df.copy()
    eps = 1e-6
    df['UTIL_1'] = df['BILL_AMT1'] / (df['LIMIT_BAL'] + eps)
    df['UTIL_2'] = df['BILL_AMT2'] / (df['LIMIT_BAL'] + eps)
    df['UTIL_3'] = df['BILL_AMT3'] / (df['LIMIT_BAL'] + eps)
    df['UTIL_4'] = df['BILL_AMT4'] / (df['LIMIT_BAL'] + eps)
    df['UTIL_5'] = df['BILL_AMT5'] / (df['LIMIT_BAL'] + eps)
    df['UTIL_6'] = df['BILL_AMT6'] / (df['LIMIT_BAL'] + eps)
    return df
x_train = create_utilization(x_train)
x_test  = create_utilization(x_test)

def create_bill_pay_ratio(df):
    df = df.copy()
    eps = 1e-6
    df['RATIO_1'] = df['PAY_AMT1'] / (df['BILL_AMT1'] + eps)
    df['RATIO_2'] = df['PAY_AMT2'] / (df['BILL_AMT2'] + eps)
    df['RATIO_3'] = df['PAY_AMT3'] / (df['BILL_AMT3'] + eps)
    df['RATIO_4'] = df['PAY_AMT4'] / (df['BILL_AMT4'] + eps)
    df['RATIO_5'] = df['PAY_AMT5'] / (df['BILL_AMT5'] + eps)
    df['RATIO_6'] = df['PAY_AMT6'] / (df['BILL_AMT6'] + eps)
    return df
x_train = create_bill_pay_ratio(x_train)
x_test  = create_bill_pay_ratio(x_test)

def create_debt_month(df):
    df = df.copy()
    df['debt_1'] = df['BILL_AMT1'] - (df['PAY_AMT1'] )
    df['debt_2'] = df['BILL_AMT2'] - (df['PAY_AMT2'] )
    df['debt_3'] = df['BILL_AMT3'] - (df['PAY_AMT3'] )
    df['debt_4'] = df['BILL_AMT4'] - (df['PAY_AMT4'])
    df['debt_5'] = df['BILL_AMT5'] - (df['PAY_AMT5'] )
    df['debt_6'] = df['BILL_AMT6'] - (df['PAY_AMT6'] )
    return df
x_train = create_debt_month(x_train)
x_test  = create_debt_month(x_test)
#
def create_max_delay(df):
    df=df.copy()
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3',
                'PAY_4', 'PAY_5', 'PAY_6']
    df['MAX_DELAY'] = df[pay_cols].max(axis=1)
    return df
x_train=create_max_delay(x_train)
x_test=create_max_delay(x_test)
#
def create_max_bill(df):
    df=df.copy()
    bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
                 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']

    df['MAX_BILL'] = df[bill_cols].max(axis=1)
    return df
x_train=create_max_bill(x_train)
x_test=create_max_bill(x_test)
#
def create_max_pay(df):
    df=df.copy()
    pay_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

    df['MAX_PAY'] = df[pay_cols].max(axis=1)
    return df
x_train=create_max_pay(x_train)
x_test=create_max_pay(x_test)

def create_max_debt(df):
    df = df.copy()
    debt_cols = ['debt_1', 'debt_2', 'debt_3', 'debt_4', 'debt_5', 'debt_6']
    df['MAX_DEBT'] = df[debt_cols].max(axis=1)
    return df
x_train = create_max_debt(x_train)
x_test = create_max_debt(x_test)

def create_avg_debt(df):
    df = df.copy()
    debt_cols = ['debt_1', 'debt_2', 'debt_3', 'debt_4', 'debt_5', 'debt_6']
    df['AVG_DEBT'] = df[debt_cols].mean(axis=1)
    return df
x_train = create_avg_debt(x_train)
x_test = create_avg_debt(x_test)


def create_avg_bill(df):
    df=df.copy()
    bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
                 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']

    df['AVG_BILL'] = df[bill_cols].mean(axis=1)
    return df
x_train=create_avg_bill(x_train)
x_test=create_avg_bill(x_test)
def create_avg_pay(df):
    df=df.copy()
    pay_cols =['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
    df['AVG_PAY']=df[pay_cols].mean(axis=1)
    return df
x_train=create_avg_pay(x_train)
x_test=create_avg_pay(x_test)

def create_avg_delay(df):
    df=df.copy()
    delay_cols = ['PAY_0', 'PAY_2', 'PAY_3',
                'PAY_4', 'PAY_5', 'PAY_6']

    df['AVG_DELAY'] = df[delay_cols].mean(axis=1)
    return df
x_train=create_avg_delay(x_train)
x_test=create_avg_delay(x_test)
#
def create_frequent_delay(df):
    df = df.copy()
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3',
                'PAY_4', 'PAY_5', 'PAY_6']
    # Count number of months with delay > 2
    df['frequent_delay'] = (df[pay_cols] >= 2).sum(axis=1)
    return df
x_train = create_frequent_delay(x_train)
x_test = create_frequent_delay(x_test)

# print(x_train.dtypes)
def scale_features(x_train, x_test):
    x_train = x_train.copy()
    x_test = x_test.copy()
    cols = [
        'LIMIT_BAL',
        'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
        'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6' ,
        'UTIL_1','UTIL_2','UTIL_3','UTIL_4','UTIL_5','UTIL_6',
        'RATIO_1', 'RATIO_2', 'RATIO_3', 'RATIO_4', 'RATIO_5', 'RATIO_6',
        'debt_1','debt_2','debt_3','debt_4','debt_5','debt_6',
        'AVG_BILL',
        'AVG_PAY',
        'AVG_DEBT',
        'MAX_BILL',
        'MAX_PAY',
        'MAX_DEBT'
    ]
    scaler = StandardScaler()
    x_train[cols] = scaler.fit_transform(x_train[cols])
    x_test[cols] = scaler.transform(x_test[cols])
    return x_train, x_test
# print(x_train.head())
x_train,x_test=scale_features(x_train,x_test)
# print(x_train.info())
# def scale_features(x_train, x_test):
#     x_train = x_train.copy()
#     x_test = x_test.copy()
#     cols = [
#         'LIMIT_BAL',
#         'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
#         'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6' ,
#         # 'UTIL_1','UTIL_2','UTIL_3','UTIL_4','UTIL_5','UTIL_6',
#         # 'RATIO_1', 'RATIO_2', 'RATIO_3', 'RATIO_4', 'RATIO_5', 'RATIO_6',
#         # 'debt_1','debt_2','debt_3','debt_4','debt_5','debt_6',
#         'AVG_BILL',
#         # 'AVG_PAY',
#         # 'AVG_DEBT',
#         'MAX_BILL',
#         # 'MAX_PAY',
#         # 'MAX_DEBT'
#     ]
#     scaler = StandardScaler()
#     x_train[cols] = scaler.fit_transform(x_train[cols])
#     x_test[cols] = scaler.transform(x_test[cols])
#     return x_train, x_test
#
# x_train,x_test=scale_features(x_train,x_test)
# def drop_out_feature(df):
#     df=df.copy()
#     drop_cols = [
#         'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
#         'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
#         'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3',
#         'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
#         'AGE',
#         'MARRIAGE',
#         'EDUCATION',
#         'new_marriage',
#         'new_age',
#         'new_education'
#     ]
#
#     df = df.drop(columns=drop_cols)
#     return df
# x_train=drop_out_feature(x_train)
# x_test=drop_out_feature(x_test)
# def pca(x_train,x_test):
#     x_train =x_train.copy()
#     x_test =x_test.copy()
#
#     pca = PCA(n_components=0.95)
#     x_train= pca.fit_transform(x_train)
#     x_test = pca.transform(x_test)
#     return x_train ,x_test
#
# x_train ,x_test=pca(x_train,x_test)
#bad
# def select_features(x_train ,x_test):
#     selector = SelectKBest(
#         score_func=f_classif,
#         k=10
#     )
#
#     x_train = selector.fit_transform(x_train, y_train)
#     x_test = selector.transform(x_test)
#     return x_train,x_test
#
# x_train,x_test=select_features(x_train,x_test)
#bad
def handle_imblanced_data(x_train,y_train):
     smote = SMOTE(random_state=42, sampling_strategy=0.7 )
     # smote = SMOTE(random_state=42 )
     x_train, y_train = smote.fit_resample(x_train, y_train)
     return x_train, y_train
# print(y_train.value_counts())
x_train,y_train=handle_imblanced_data(x_train,y_train)
# print(x_train.dtypes)
# print(y_train.value_counts())
# def handle_imblanced_data(x_train, y_train):
#     # ada = ADASYN(random_state=42 , sampling_strategy=0.7)
#     ada = ADASYN(random_state=42 )
#
#     x_train, y_train = ada.fit_resample(x_train, y_train)
#     return x_train, y_train
# x_train, y_train = handle_imblanced_data(x_train, y_train)
# print(x_train.dtypes)
# SVC(
#     C=1.0,
#     kernel='rbf',
#     degree=3,
#     gamma='scale',
#     coef0=0.0,
#     shrinking=True,
#     probability=False,
#     tol=1e-3,
#     cache_size=200,
#     class_weight=None,
#     verbose=False,
#     max_iter=-1,
#     decision_function_shape='ovr',
#     break_ties=False,
#     random_state=None
# )
def model():
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import make_scorer, recall_score
    svm = SVC()
    param_grid = {
        "C": [0.5],
        "kernel": ["rbf"],
        "gamma": [0.01],
        "class_weight": ["balanced"]
    }
    recall_scorer = make_scorer(recall_score)
    grid = GridSearchCV(
        estimator=svm,
        param_grid=param_grid,
        scoring=recall_scorer,
        cv=5,
        n_jobs=-1,
        verbose=2
    )
    grid.fit(x_train, y_train)

    print("Best Recall:", grid.best_score_)
    print("Best Params:", grid.best_params_)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(x_test)
    from sklearn.metrics import confusion_matrix, classification_report
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    # Best
            # Params: {'C': 10, 'class_weight': None, 'gamma': 0.1, 'kernel': 'rbf'}
    #not good
    #ok
# model()
def model_1():
    svm = SVC(
            class_weight="balanced",
            C=1,
            kernel='rbf',
            gamma =0.01
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    # kf = KFold(n_splits=10, shuffle=True, random_state=42)
    y_train_cv_pred = cross_val_predict(svm, x_train, y_train, cv=kf)
    print("===== K-FOLD CV RESULT (TRAIN) =====")
    print("Confusion Matrix:\n", confusion_matrix(y_train, y_train_cv_pred))
    print("\nClassification Report:\n", classification_report(y_train, y_train_cv_pred))
    print("Precision:", precision_score(y_train, y_train_cv_pred))
    print("Recall:", recall_score(y_train, y_train_cv_pred))
    svm.fit(x_train, y_train)
    y_test_pred = svm.predict(x_test)


    print("\n===== TEST RESULT =====")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred))
    print("Accuracy:", accuracy_score(y_test, y_test_pred))
    print("Precision:", precision_score(y_test, y_test_pred))
    print("Reca ll:", recall_score(y_test, y_test_pred))
# model_1()

def model_2():
    logistic = LogisticRegression(
        C=400,
        solver='lbfgs',
        class_weight='balanced',
        max_iter=5000,
        random_state=42
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_train_cv_pred = cross_val_predict(logistic, x_train, y_train, cv=kf)
    print("===== K-FOLD CV RESULT (TRAIN) =====")
    print("Confusion Matrix:\n", confusion_matrix(y_train, y_train_cv_pred))
    print("\nClassification Report:\n", classification_report(y_train, y_train_cv_pred))
    print("Precision:", precision_score(y_train, y_train_cv_pred))
    print("Recall:", recall_score(y_train, y_train_cv_pred))
    logistic.fit(x_train, y_train)
    y_test_pred = logistic.predict(x_test)


    print("\n===== TEST RESULT =====")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred))
    print("Accuracy:", accuracy_score(y_test, y_test_pred))
    print("Precision:", precision_score(y_test, y_test_pred))
    print("Recall:", recall_score(y_test, y_test_pred))
# model_2()
def model_3():
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=20,
        min_samples_split=30,
        min_samples_leaf=10,
        max_features='sqrt',
        # class_weight='balanced',
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
        criterion='gini'
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_train_cv_pred = cross_val_predict(rf, x_train, y_train, cv=kf)
    print("===== K-FOLD CV RESULT (TRAIN) =====")
    print("Confusion Matrix:\n", confusion_matrix(y_train, y_train_cv_pred))
    print("\nClassification Report:\n", classification_report(y_train, y_train_cv_pred))
    print("Precision:", precision_score(y_train, y_train_cv_pred))
    print("Recall:", recall_score(y_train, y_train_cv_pred))
    rf.fit(x_train, y_train)
    y_test_pred = rf.predict(x_test)

    print("\n===== TEST RESULT =====")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred))
    print("Accuracy:", accuracy_score(y_test, y_test_pred))
    print("Precision:", precision_score(y_test, y_test_pred))
    print("Recall:", recall_score(y_test, y_test_pred))

model_3()
def model_4():
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score
    model = GaussianNB(
        var_smoothing=1e-2,
        priors=[0.7, 0.3]
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_train_cv_pred = cross_val_predict(model, x_train, y_train, cv=kf)
    print("===== K-FOLD CV RESULT (TRAIN) =====")
    print("Confusion Matrix:\n", confusion_matrix(y_train, y_train_cv_pred))
    print("\nClassification Report:\n", classification_report(y_train, y_train_cv_pred))
    print("Precision:", precision_score(y_train, y_train_cv_pred))
    print("Recall:", recall_score(y_train, y_train_cv_pred))
    model.fit(x_train, y_train)
    y_test_pred = model.predict(x_test)
    print("\n===== TEST RESULT =====")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred))
    print("Accuracy:", accuracy_score(y_test, y_test_pred))
    print("Precision:", precision_score(y_test, y_test_pred))
    print("Recall:", recall_score(y_test, y_test_pred))

# model_4()
