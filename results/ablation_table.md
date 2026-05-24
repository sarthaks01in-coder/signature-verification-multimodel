| Config                 | Model               |   accuracy |     f1 |     far |     frr |      fit_s |
|:-----------------------|:--------------------|-----------:|-------:|--------:|--------:|-----------:|
| Abs diff only          | Logistic Regression |     0.6164 | 0.5623 | 26.0000 | 50.7143 |     3.0168 |
| Abs diff only          | Random Forest       |     0.6357 | 0.5619 | 19.5714 | 53.2857 |     4.5812 |
| Abs diff only          | XGBoost             |     0.6429 | 0.5812 | 21.0000 | 50.4286 |   196.4166 |
| + squared diff         | Logistic Regression |     0.6221 | 0.5490 | 21.5714 | 54.0000 |     5.5454 |
| + squared diff         | Random Forest       |     0.6443 | 0.5736 | 19.0000 | 52.1429 |     6.3030 |
| + squared diff         | XGBoost             |     0.6464 | 0.5837 | 20.2857 | 50.4286 |   551.4204 |
| + element-wise product | Logistic Regression |     0.6529 | 0.5661 | 14.7143 | 54.7143 |     3.3528 |
| + element-wise product | Random Forest       |     0.6514 | 0.5771 | 17.2857 | 52.4286 |     5.5022 |
| + element-wise product | XGBoost             |     0.6629 | 0.5852 | 15.0000 | 52.4286 | 60114.8950 |
| + L2 + cosine scalars  | Logistic Regression |     0.6529 | 0.5676 | 15.0000 | 54.4286 |     4.2099 |
| + L2 + cosine scalars  | Random Forest       |     0.6679 | 0.5903 | 14.2857 | 52.1429 |     6.5064 |
| + L2 + cosine scalars  | XGBoost             |     0.6957 | 0.6353 | 13.8571 | 47.0000 |   941.4184 |