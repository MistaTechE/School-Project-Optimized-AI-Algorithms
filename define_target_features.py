#dfine the target, features,

def define_model(dataframe):

    #define target
    target = "healthRiskScore"

    #define features
    features = [
        "tempmax", "tempmin", "pm2.5", "no2", "co2",
        "humidity", "pressure", "windspeed", "precip",
        "dayOfWeek", "isWeekend", "severityScore", "uvindex"
        "conditionCode", "moonphase", "heatIndex"
    ]

    X = data[features]   #feature matrix
    y = data[target]     #target vector



