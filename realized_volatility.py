# Entry point for the user's realized-volatility option experiment.
from control_variates import compare_estimators

if __name__ == '__main__':
    for key, value in compare_estimators().items():
        print(f'{key} = {value}')
