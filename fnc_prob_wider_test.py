import fnc_prob_wider as f

def test_1():
    model = f.NetWider()
    assert model.conv1.out_channels==8, 'The hyper-parameters in Conv1 are incorrect'

def test_2():
    model = f.NetWider()
    assert model.fc1.in_features==8*7*7, 'The hyper-parameters in fc1 are incorrect'
    assert model.fc1.out_features==16, 'The hyper-parameters in fc1 are incorrect'

def test_3():
    model = f.NetWider()
    assert model.fc2.in_features==16, 'The hyper-parameters in fc2 are incorrect'
    assert model.fc2.out_features==10, 'The hyper-parameters in fc2 are incorrect'

    
if __name__ == "__main__":
    test_1()
    test_2()
    test_3()
