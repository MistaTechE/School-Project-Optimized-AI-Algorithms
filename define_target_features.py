#define the target, features,
from sklearn.model_selection import train_test_split
def define_model(dataframe):

    #define target
    target = "healthRiskScore"

    #define features
    features = [
        "tempmax", "tempmin", "pm2.5", "no2", "co2",
        "humidity", "pressure", "windspeed", "precip",
        "dayOfWeek", "isWeekend", "severityScore"
    ]

    X = dataframe[features]   #feature matrix
    y = dataframe[target]     #target vector



    #split into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test, features



