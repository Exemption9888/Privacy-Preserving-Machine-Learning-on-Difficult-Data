# INSTALL requirements.txt BEFORE  STARTING

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl

from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# For importing Heart Disease Dataset

from ucimlrepo import fetch_ucirepo
from flwr.common import (
    ndarrays_to_parameters,
    parameters_to_ndarrays
)

# Global Variables

SEED = 42

NUM_CLIENTS = 5
NUM_ROUNDS = 30

# Controls heterogeneity
# Low values for high heterogeneity
# High values for low heterogeneity

DIRICHLET_ALPHA = 1.0

LOCAL_EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 0.001

# Controls size of 'jumps'
# Early 'jumps' are larger
# Later 'jumps' are smaller

SOFTMAX_TEMPERATURE = 1000

GLOBAL_EVAL_HISTORY = []

DEVICE = torch.device( "cpu" )

random.seed( SEED )
np.random.seed( SEED )
torch.manual_seed( SEED )

# History of rounds will be stored in a subdirectory

os.makedirs( "results", exist_ok=True )

# Loads Heart Disease Dataset
# Normalizes and creates 80/20 train/test split

def load_heart_data():

    url = (
        "https://archive.ics.uci.edu/static/public/"
        "45/data.csv"
    )

    raw = pd.read_csv(
        url,
        na_values=["?"]
    )

    X = raw.drop(columns=["num"]).copy()
    y = raw["num"].copy()

    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    valid = y.notna()

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)

    y = (y > 0).astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return (
        X_train.astype(np.float32),
        X_test.astype(np.float32),
        y_train.to_numpy().astype(np.int64),
        y_test.to_numpy().astype(np.int64)
    )

# Application of Dirichlet Distribution for client datasets

def dirichlet_partition( X, y, num_clients, alpha ):

    for attempt in range( 100 ):

        client_indices = [ [] for _ in range( num_clients ) ]

        for label in np.unique( y ):

            indices = np.where( y == label )[ 0 ]
            np.random.shuffle( indices )

            proportions = np.random.dirichlet(
                np.repeat( alpha, num_clients )
            )

            counts = np.random.multinomial(
                len( indices ), proportions
            )

            start = 0

            for client_id, count in enumerate( counts ):

                client_indices[ client_id ].extend(
                    indices[ start:start + count ]
                )

                start += count

        if min( map( len, client_indices ) ) >= 5:
            break
    else:
        raise RuntimeError(
            "Unable to generate valid client partitions."
        )

    return [
        ( X[ idx ], y[ idx ] )
        for idx in client_indices
    ]

# Global neural network model

class HeartDiseaseNet( nn.Module ):

    def __init__( self, input_size ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear( input_size, 32 ),
            nn.ReLU(),

            nn.Linear( 32, 16 ),
            nn.ReLU(),

            nn.Linear( 16, 2 )

        )

    def forward( self, x ):

        return self.network( x )

# Extracts values of weights

def get_weights( model ):

    return [
        value.cpu().numpy()
        for value in model.state_dict().values()
    ]

# Defines values of weights

def set_weights( model, weights ):

    state_dict = model.state_dict()

    new_state_dict = {}

    for ( key, old_value ), new_value in zip(
        state_dict.items(), weights
    ):
        new_state_dict[key] = torch.tensor(
            new_value,
            dtype=old_value.dtype
        )

    model.load_state_dict( new_state_dict )

# Evaluates loss of models

def train_model( model, train_loader ):

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr = LEARNING_RATE
    )

    model.train()

    for epoch in range( LOCAL_EPOCHS ):

        for inputs, labels in train_loader:

            inputs = inputs.to( DEVICE )
            labels = labels.to( DEVICE )

            optimizer.zero_grad()

            outputs = model( inputs )

            loss = criterion( outputs, labels )

            loss.backward()

            optimizer.step()

# Test global model

def evaluate_model( model, X, y ):

    model.eval()

    inputs = torch.tensor(
        X, dtype=torch.float32
    ).to( DEVICE )

    with torch.no_grad():

        outputs = model( inputs )

        predictions = torch.argmax(
            outputs, dim=1
        ).cpu().numpy()

    accuracy = accuracy_score( y, predictions )

    return accuracy

# Client neural network model

class HeartDiseaseClient( fl.client.NumPyClient ):

    def __init__( self, X, y, input_size ):

        self.model = HeartDiseaseNet( input_size ).to( DEVICE )

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=SEED
        )

        self.X_val = X_val
        self.y_val = y_val

        dataset = TensorDataset(
            torch.tensor( X_train, dtype=torch.float32 ),
            torch.tensor( y_train, dtype=torch.long )
        )

        self.train_loader = DataLoader(
            dataset,
            batch_size = BATCH_SIZE,
            shuffle = True
        )

    def get_parameters( self, config ):

        return get_weights( self.model )

    def fit( self, parameters, config ):

        set_weights( self.model, parameters )

        train_model(
            self.model,
            self.train_loader
        )

        validation_accuracy = evaluate_model(
            self.model,
            self.X_val,
            self.y_val
        )

        return (
            get_weights( self.model ),
            len( self.train_loader.dataset ),
            {
                "val_accuracy": float( validation_accuracy )
            }
        )

    def evaluate( self, parameters, config ):

        set_weights( self.model, parameters )

        accuracy = evaluate_model(
            self.model,
            self.X_val,
            self.y_val
        )

        return (
            1.0 - accuracy,
            len( self.X_val ),
            { "accuracy": float( accuracy ) }
        )

# Implementation of Softmax-FedAvg strategy

class SoftmaxFedAvg( fl.server.strategy.FedAvg ):

    def __init__( self, *args, temperature=1.0, **kwargs ):

        super().__init__( *args, **kwargs )

        self.initial_temperature = temperature
        self.temperature = temperature
        self.history = []
        self.final_parameters = None

    def aggregate_fit(
            self,
            server_round,
            results,
            failures
    ):

        if not results:
            return None, {}

        if failures:
            print( "Warning: some clients failed." )

        current_temperature = self.initial_temperature / (1.25 ** (server_round - 1))
        self.temperature = current_temperature

        client_weights = []
        client_scores = []

        for client_proxy, fit_res in results:

            weights = parameters_to_ndarrays(
                fit_res.parameters
            )

            score = fit_res.metrics[ "val_accuracy" ]

            client_weights.append( weights )
            client_scores.append( score )

        scores = np.array(
            client_scores,
            dtype=np.float64
        )

        logits = scores * current_temperature

        logits = logits - np.max( logits )

        exp_scores = np.exp( logits )

        aggregation_weights = (
            exp_scores / np.sum( exp_scores )
        )

        aggregated_parameters = []

        for layer_idx in range( len( client_weights[ 0 ] ) ):

            weighted_layer = np.zeros_like(
                client_weights[ 0 ][ layer_idx ],
                dtype=np.float64
            )

            for client_idx in range( len( results ) ):

                weighted_layer += (
                    aggregation_weights[ client_idx ]
                    * client_weights[ client_idx ][ layer_idx ]
                )

            aggregated_parameters.append(
                weighted_layer.astype(
                    client_weights[ 0 ][ layer_idx ].dtype
                )
            )

        round_info = {
            "round": server_round,
            "client_scores": client_scores,
            "aggregation_weights": aggregation_weights.tolist()
        }

        self.history.append( round_info )

        print( f"\nRound { server_round } aggregation:" )

        for i, weight in enumerate( aggregation_weights ):

            print(
                f"Client { i }: "
                f"accuracy={client_scores[i]:.4f}, "
                f"weight={weight:.4f}"
            )

        self.final_parameters = aggregated_parameters

        return (
            ndarrays_to_parameters( aggregated_parameters ),
            {
                "mean_client_accuracy": float( np.mean( scores ) )
            }
        )

# Implementation of FedAvg strategy

class StandardFedAvg(fl.server.strategy.FedAvg):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_parameters = None

    def aggregate_fit(self, server_round, results, failures):

        parameters, metrics = super().aggregate_fit(
            server_round,
            results,
            failures
        )

        if parameters is not None:
            self.final_parameters = parameters_to_ndarrays(
                parameters
            )

        return parameters, metrics

X_TEST = None
Y_TEST = None
INPUT_SIZE = None

# Experiment in earnest

def global_evaluate(server_round, parameters, config):

    model = HeartDiseaseNet(INPUT_SIZE).to(DEVICE)

    weights = parameters

    set_weights(model, weights)

    model.eval()

    inputs = torch.tensor(
        X_TEST,
        dtype=torch.float32
    ).to( DEVICE )

    with torch.no_grad():

        outputs = model( inputs )

        predictions = torch.argmax(
            outputs, dim=1
        ).cpu().numpy()

    accuracy = accuracy_score( Y_TEST, predictions )

    precision = precision_score(
        Y_TEST, predictions, zero_division=0
    )

    recall = recall_score(
        Y_TEST, predictions, zero_division=0
    )

    f1 = f1_score(
        Y_TEST, predictions, zero_division=0
    )

    loss = nn.CrossEntropyLoss()(
        outputs,
        torch.tensor(
            Y_TEST,
            dtype=torch.long
        ).to( DEVICE )
    ).item()

    GLOBAL_EVAL_HISTORY.append({
        "round": server_round,
        "loss": float(loss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    })

    print( f"\nGlobal Evaluation - Round { server_round }" )
    print( f"Accuracy:   {accuracy:.4f}" )
    print( f"Precision:  {precision:.4f}" )
    print( f"Recall:     {recall:.4f}" )
    print( f"F1 Score:   {f1:.4f}" )

    return loss, {
        "accuracy": float( accuracy ),
        "precision": float( precision ),
        "recall": float( recall ),
        "f1": float( f1 )
    }

def main():

    global X_TEST, Y_TEST, INPUT_SIZE
    global GLOBAL_EVAL_HISTORY

    X_train, X_TEST, y_train, Y_TEST = load_heart_data()

    INPUT_SIZE = X_train.shape[1]

    partitions = dirichlet_partition(
        X_train,
        y_train,
        NUM_CLIENTS,
        DIRICHLET_ALPHA
    )

    print("\nClient data distribution:")

    for i, (X, y) in enumerate(partitions):

        print(
            f"Client {i}: "
            f"samples={len(y)}, "
            f"no disease={np.sum(y == 0)}, "
            f"disease={np.sum(y == 1)}"
        )

    def client_fn(cid):

        X, y = partitions[int(cid)]

        return HeartDiseaseClient(
            X, y, INPUT_SIZE
        ).to_client()

    global_model = HeartDiseaseNet(INPUT_SIZE)

    initial_parameters = ndarrays_to_parameters(
        get_weights(global_model)
    )

    strategy_args = {
        "fraction_fit": 1.0,
        "fraction_evaluate": 0.0,
        "min_fit_clients": NUM_CLIENTS,
        "min_available_clients": NUM_CLIENTS,
        "initial_parameters": initial_parameters,
        "evaluate_fn": global_evaluate,
        "accept_failures": False
    }

    def run_experiment(name, strategy):

        global GLOBAL_EVAL_HISTORY

        print("\n" + "=" * 55)
        print(f"Starting {name}")
        print("=" * 55)

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        GLOBAL_EVAL_HISTORY = []

        fl.simulation.start_simulation(

            client_fn=client_fn,

            num_clients=NUM_CLIENTS,

            config=fl.server.ServerConfig(
                num_rounds=NUM_ROUNDS
            ),

            strategy=strategy,

            client_resources={
                "num_cpus": 1
            }
        )

        final_model = HeartDiseaseNet(INPUT_SIZE)

        set_weights(
            final_model,
            strategy.final_parameters
        )

        torch.save(
            final_model.state_dict(),
            f"results/{name}_model.pt"
        )

        pd.DataFrame(GLOBAL_EVAL_HISTORY).to_json(
            f"results/{name}_metrics.json",
            orient="records",
            indent=4
        )

        if isinstance(strategy, SoftmaxFedAvg):

            pd.DataFrame(strategy.history).to_json(
                "results/softmax_aggregation.json",
                orient="records",
                indent=4
            )

        print(f"\n{name} completed.")

    fedavg_strategy = StandardFedAvg(
        **strategy_args
    )

    run_experiment(
        "fedavg",
        fedavg_strategy
    )

    softmax_strategy = SoftmaxFedAvg(
        **strategy_args,
        temperature=SOFTMAX_TEMPERATURE
    )

    run_experiment(
        "softmax_fedavg",
        softmax_strategy
    )

    print("\n" + "=" * 55)
    print("Both federated learning experiments completed.")
    print("=" * 55)

if __name__ == "__main__":

    main()