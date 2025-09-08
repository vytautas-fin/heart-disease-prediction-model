import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns

from sklearn.metrics import (accuracy_score,
                            precision_score,
                            recall_score,
                            f1_score, 
                            confusion_matrix,
                            roc_curve,
                            roc_auc_score,
                            precision_recall_curve,
                            average_precision_score,
                            fbeta_score)

def get_performance_metrics(y_actual, y_predicted, y_prob, 
                            threshold=0.5, beta=2, 
                            model_name='Model', evaluation_set='Test Set', parameters='-', 
                            col_name = 'Experiment X'):
    """
    Calculates a comprehensive set of performance metrics for a binary classification model
    and returns them as a single-row pandas DataFrame.

    Args:
        y_actual (array-like): True labels for the data.
        y_predicted (array-like): Predicted labels (0 or 1) for the data.
        y_prob (array-like): Predicted probabilities for the positive class (class 1).
        threshold (float, optional): The decision threshold used to get y_predicted. Defaults to 0.5.
        beta (float, optional): The beta value for the F-beta score. Defaults to 2 (F2-score).
        model_name (str, optional): The name of the model experiment. Defaults to 'Model'.
        evaluation_set (str, optional): The set on which evaluation is performed (e.g., 'Test', 'Train CV').
        parameters (str, optional): A brief description of key model parameters.
        col_name (str, optional): The name of the experiment or model version.

    Returns:
        pandas.DataFrame: A single-row DataFrame containing all the calculated metrics.
    """
    # Calculate all the metrics
    accuracy = accuracy_score(y_actual, y_predicted)
    precision = precision_score(y_actual, y_predicted)
    recall = recall_score(y_actual, y_predicted)
    specificity = recall_score(y_actual, y_predicted, pos_label=0)
    f1 = f1_score(y_actual, y_predicted)
    fbeta = fbeta_score(y_actual, y_predicted, beta=beta, zero_division=0)
    roc_auc = roc_auc_score(y_actual, y_prob)
    pr_auc = average_precision_score(y_actual, y_prob)

    # Organize the data into a dictionary
    data = {'Model Name': [model_name],
            'Evaluation Set': [evaluation_set],
            'Parameters': [parameters],
            'Threshold': [threshold],
            'Accuracy': [accuracy],
            'Precision': [precision],
            'Recall (Sensitivity)': [recall],
            'Specificity': [specificity],
            'F1-Score': [f1],
            f'F{beta}-Score': [fbeta],
            'ROC-AUC': [roc_auc],
            'PR-AUC': [pr_auc]
            
    }

    # Create the DataFrame
    df = pd.DataFrame(data)
    
    # Round numeric columns to 3 decimal places for readability
    numeric_cols = ['Accuracy', 'Precision', 'Recall (Sensitivity)', 'Specificity', 'F1-Score', f'F{beta}-Score', 'ROC-AUC', 'Threshold', 'PR-AUC']
    df[numeric_cols] = df[numeric_cols].round(3)
    
    # Truncate long comments to prevent wide columns
    #df['Parameters'] = df['Parameters'].apply(lambda x: (x[:97] + '...') if isinstance(x, str) and len(x) > 100 else x)
    
    df = df.T
    df.columns = [col_name]
    return df

def compare_models(model_1, model_2):
    """
    Combines two model performance DataFrames and calculates 
    the percentage change in their numeric metrics.

    Args:
        model_1 (pd.DataFrame): The first model's performance report.
        model_2 (pd.DataFrame): The second model's performance report.

    Returns:
        pd.DataFrame: A combined DataFrame with a 'Change' column.
    """
    # Combine the two model reports side-by-side
    models = pd.concat([model_1, model_2], axis = 1)
    # Define the list of numeric metrics to compare
    metrics_to_compare = [
        'Accuracy', 'Precision', 'Recall (Sensitivity)', 'Recall', 'Specificity',
        'F1-Score', 'F2-Score', 'ROC-AUC', 'PR-AUC'
    ]
    # Filter for metrics that are actually present in the DataFrame index
    metrics_present = [metric for metric in metrics_to_compare if metric in models.index]
    numeric_data = models.loc[metrics_present]

    # Calculate the percenage change between the two models for each metric
    percent_change = numeric_data.astype(float).pct_change(axis=1).iloc[:, 1]

    # Format the change into a readable percentage string
    formatted_change = percent_change.mul(100).map('{:+.1f}%'.format)
    # Add the formatted change as a new column
    models['Change'] = formatted_change
    # Fill the resulting NaN/missing values with an empty string
    models['Change'] = models['Change'].fillna('')
   
    return models

def draw_roc_curve(y_actual, y_prob, title = 'ROC Curve', youdens_optimal = True):
    '''
    Optimal point maximizes the true positive rate while simultaneously minimizing the false positive rate
    '''
    fpr, tpr, thresholds = roc_curve(y_actual, y_prob) # tpr = recall, # fpr = FP / (FP+TN)
    
    J = tpr - fpr #  Youden’s J statistic.
    ix = np.argmax(J)
    optimal_threshold = round(thresholds[ix], 3) # Get and round the optimal threshold value
    auc = round(roc_auc_score(y_actual, y_prob),3)
    plt.plot([0,1], [0,1], linestyle='--', label='Random classifier', color = '#646369')
    plt.plot(fpr, tpr, label="ROC curve, AUC="+str(auc), alpha = 0.7)
    if youdens_optimal:
        plt.scatter(fpr[ix], tpr[ix], marker='o', color='#C3514E', label=f"Youden's Optimal Threshold ({optimal_threshold})")
    plt.legend(loc='best')
    plt.xlabel("False Positive Rate (1-Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.title(title)
    plt.grid(True)
    plt.show()

def draw_precision_recall_curve(y_actual: np.ndarray, y_prob: np.ndarray, beta = 2, title = 'Precision-Recall Curve', show_thresholds = True):
    """
    Draws a Precision-Recall Curve and calculates the Area Under the Precision-Recall Curve (PR-AUC).

    Parameters:
        y_actual (np.ndarray): True binary labels.
        y_prob (np.ndarray): Predicted probabilities for the positive class.
        beta (float, optional): The beta value for the F-beta score. Defaults to 2 (F2-score).
        title (str, optional): The title of the plot. Defaults to 'Precision-Recall Curve'.
    """
    # Calculate precision, recall, and thresholds
    precision, recall, thresholds = precision_recall_curve(y_actual, y_prob)

    # Create an empty list to store the score for each threshold
    fbeta_scores = []

    for threshold in thresholds:
    # Convert probabilities to predictions using the CURRENT threshold
        y_predicted = (y_prob >= threshold).astype(int)
        fbeta = fbeta_score(y_actual, y_predicted, beta=beta, zero_division=0)
        fbeta_scores.append(fbeta)

    # Calculate F1-Scores for each precision-recall point
    f1_scores = 2 * (precision * recall) / (precision + recall)
    f1_scores = f1_scores[:-1] # Remove the last value which can be NaN

    # Find the best threshold for F1-Score
    best_f1_index = np.argmax(f1_scores)
    best_threshold = thresholds[best_f1_index]
    # Find the best threshold for F{beta}-Score
    best_fbeta_index = np.argmax(fbeta_scores)
    best_fbeta_threshold = thresholds[best_fbeta_index]

    # Correctly calculate PR-AUC (Average Precision Score)
    # average_precision_score computes the area under the PR curve.
    pr_auc = round(average_precision_score(y_actual, y_prob), 3)

    # Plot the Precision-Recall curve with the correct PR-AUC in the legend
    plt.plot(recall, precision, label=f'Precision-Recall curve (PR-AUC={pr_auc})')

    if show_thresholds:
        # Plot the best threshold (the one that maximizes the F1-Score)
        plt.scatter(recall[best_f1_index], precision[best_f1_index], 
                    marker='o', color="#C24945", s=100, 
                    label=f'Best F1-Score Threshold ({best_threshold:.2f})')

        # Plot the best threshold (the one that maximizes the F{beta}-Score)
        plt.scatter(recall[best_fbeta_index], precision[best_fbeta_index], 
                    marker='o', color="#FCB61E", s=100, 
                    label=f'Best F{beta}-Score Threshold ({best_fbeta_threshold:.2f})')
    
    # Optionally, plot the baseline (random classifier performance)
    # For a random classifier, precision = proportion of positive class
    random_guess_baseline= len(y_actual[y_actual==1]) / len(y_actual)
    plt.plot([0, 1], [random_guess_baseline, random_guess_baseline], linestyle='--', color = '#646369', 
             label=f'Random guess baseline (Class Proportion={random_guess_baseline:.2f})')

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.title(title)
    plt.legend()
    plt.grid(True) # Ensure grid is explicitly set to True
    plt.show()


def draw_confusion_matrix(y_actual, y_predicted, title = 'Confusion Matrix'):
    
    cm = confusion_matrix(y_actual, y_predicted)
    conf_matrix_df = pd.DataFrame(data=cm, columns=['Predicted: 0','Predicted: 1'],index=['Actual: 0','Actual: 1'])
    tn, fp, fn, tp = cm.ravel()
    
    actual_0_total = tn + fp
    actual_1_total = fn + tp

    
    text_labels = np.array([['True Negative', 'False Positive'],
                            ['False Negative', 'True Positive']])
    # Create the annotation strings
    tn_str = f"{text_labels[0,0]}\n\n{tn:,}\n\n({tn/actual_0_total:.2%})"
    fp_str = f"{text_labels[0,1]}\n\n{fp:,}\n\n({fp/actual_0_total:.2%})"
    fn_str = f"{text_labels[1,0]}\n\n{fn:,}\n\n({fn/actual_1_total:.2%})"
    tp_str = f"{text_labels[1,1]}\n\n{tp:,}\n\n({tp/actual_1_total:.2%})"
    annotation_strings = np.array([[tn_str, fp_str], [fn_str, tp_str]])
      

    # Define custom colors: one for 'good' (TN, TP) and one for 'bad' (FP, FN)
    custom_cmap = ListedColormap(["#40916c", "#b2675e"])
    # Create a category matrix to map colors to cells
    category_matrix = np.array([[0, 1], [1, 0]])

    # drawing heatmap 
    ax = sns.heatmap(category_matrix, annot=annotation_strings, fmt="", cmap=custom_cmap, cbar=False)
    
    # Customize the appearance
    ax.tick_params(left=False, bottom=False, which="both")
    ax.set_yticklabels(conf_matrix_df.index, rotation=0)
    ax.set_xticklabels(conf_matrix_df.columns)
    plt.ylabel("Actual Label", labelpad=5)
    plt.xlabel("Predicted Label", labelpad=5)
    plt.suptitle(title,  
                 fontweight='bold', color="#646369", 
                 x=0.13, y=1.05, ha = 'left')
    
    plt.figtext(x=0.13, y=0.95, 
                s="Percentages are based on the actual class (row total)", 
                ha="left",
                fontsize='small', color="#646369",)

    plt.show()

def draw_corr_plot(df, title='Correlation Heatmap', size=(8, 6)):
    '''
    Draw a correlation heatmap.
    Correlations calculated using pearson correlation coefficient (default)
    '''
    df = df.copy()
    num_df = df.select_dtypes(include=np.number)
    corr = num_df.corr(method='pearson') # pearson : standard correlation coefficient

    # Create a mask with zeros and ones of the same shape as the correlation matrix
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1) # k=1 excludes the diagonal from hidden values

    # Plot the heatmap
    fig, ax = plt.subplots(figsize=size)
    sns.heatmap(corr,
                annot=True,
                linewidths=.5, 
                square=True,
                vmin=-1, 
                vmax=1, 
                fmt='.2f', 
                mask=mask,
                annot_kws={"fontsize":9},
                cmap = sns.diverging_palette(0, 145, s=80, as_cmap=True),
                cbar_kws={"shrink": 0.8} 
            )

    plt.title(title, fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')

    ax.minorticks_off()

    # Remove minor ticks from colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.minorticks_off()

    
    plt.tight_layout()
    plt.show()


def tune_thresholds_metrics(y_actual: np.ndarray, y_prob: np.ndarray, beta = 2,  threshold_step: float = 0.01) -> pd.DataFrame:
    """
    Evaluates model performance metrics (Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC)
    across a range of classification thresholds.

    Parameters:
        y_actual (np.ndarray): True binary labels.
        y_prob (np.ndarray): Predicted probabilities for the positive class.
        beta (float, optional): The beta value for the F-beta score. Defaults to 2 (F2-score).
        threshold_step (float): The step size for iterating through thresholds (e.g., 0.01 for 0.0, 0.01, ..., 1.0).

    Returns:
        pd.DataFrame: A DataFrame where each row represents a threshold and its corresponding metrics.
    """
    if not (0 < threshold_step <= 1):
        raise ValueError("threshold_step must be between 0 and 1 (exclusive of 0).")

    thresholds = np.arange(0, 1 + threshold_step, threshold_step)
    metrics_list = []

    # Calculate ROC-AUC once, as it's threshold-independent
    base_roc_auc = roc_auc_score(y_actual, y_prob)

    for threshold in thresholds:
        # Convert probabilities to binary predictions using the current threshold
        y_predicted = (y_prob >= threshold).astype(int)

        # Calculate metrics for the current threshold
        accuracy = accuracy_score(y_actual, y_predicted)
        precision = precision_score(y_actual, y_predicted, zero_division=0) # zero_division handles cases with no positive predictions
        recall = recall_score(y_actual, y_predicted, zero_division=0)
        specificity = recall_score(y_actual, y_predicted, pos_label=0, zero_division=0) # Specificity is recall for the negative class
        f1 = f1_score(y_actual, y_predicted, zero_division=0)
        fbeta = fbeta_score(y_actual, y_predicted, beta=beta, zero_division=0)

        metrics_list.append({
            'Threshold': round(threshold, 4), # Round threshold for cleaner display
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'Specificity': specificity,
            'F1-Score': f1,
            f'F{beta}-Score': fbeta,
            'ROC-AUC': base_roc_auc # ROC-AUC is constant across thresholds
        })

    metrics_df = pd.DataFrame(metrics_list)

    # Round numeric columns for cleaner display
    numeric_cols = ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1-Score', f'F{beta}-Score', 'ROC-AUC']
    metrics_df[numeric_cols] = metrics_df[numeric_cols].round(4) # Round to 4 decimal places for metrics

    return metrics_df

def find_optimal_threshold(metrics_df: pd.DataFrame, optimize_metric: str = 'F1-Score'):
    """
    Finds the optimal threshold from a DataFrame of metrics by maximizing a specified metric.

    Parameters:
        metrics_df (pd.DataFrame): DataFrame of metrics generated by tune_thresholds_metrics.
        optimize_metric (str): The name of the metric to maximize (e.g., 'F1-Score', 'Recall', 'Precision').

    Returns:
        Tuple[float, Dict[str, float]]: A tuple containing the optimal threshold and a dictionary
                                        of all metrics at that optimal threshold.
    """
    if optimize_metric not in metrics_df.columns:
        raise ValueError(f"Optimization metric '{optimize_metric}' not found in DataFrame columns.")

    # Find the row with the maximum value for the optimize_metric
    optimal_row = metrics_df.loc[metrics_df[optimize_metric].idxmax()]

    optimal_threshold = optimal_row['Threshold']
    optimal_metrics = optimal_row.drop('Threshold').to_dict() # Convert metrics to a dictionary

    return optimal_threshold, optimal_metrics