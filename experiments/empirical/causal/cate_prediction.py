"""Original control-only untreated-outcome predictions for CATE baselines."""
import numpy as np

def untreated_mean(model, method, X, T, Y, X_query):
    """mu_0(x) on the original outcome scale, from control units only."""
    if method == 'T-learner':
        prediction = model._learner.models[0].predict(model._transform_x(X_query))
    elif method == 'CausalPFN':
        import torch
        estimator = model._ensure_cate_estimator()
        query = model._transform_x(X_query)
        if estimator.max_feature_size is not None and query.shape[1] > estimator.max_feature_size:
            query = estimator.x_dim_transformer.transform(query)
        control = np.isclose(estimator.t_train, 0)
        if control.sum() > estimator.max_context_length:
            raise ValueError("control-only context exceeds CausalPFN's context length")
        device = estimator.device
        as_batch = lambda array: torch.from_numpy(np.asarray(array)).to(device).unsqueeze(0).float()
        estimator.icl_model.eval()
        with torch.no_grad():
            result = estimator.icl_model.predict_cepo(X_context=as_batch(estimator.X_train[control]), t_context=as_batch(estimator.t_train[control]), y_context=as_batch(estimator.y_train[control]), X_query=as_batch(query), t_query=as_batch(np.zeros(query.shape[0], dtype=query.dtype)), n_samples=None, temperature=torch.tensor([estimator.prediction_temperature], device=device))
        prediction = result.squeeze(0).squeeze(0).cpu().numpy()
    else:
        raise ValueError(method)
    scaler = model._y_scaler
    return np.asarray(prediction, dtype=np.float64).reshape(-1) * scaler.scale_[0] + scaler.mean_[0]
