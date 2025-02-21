import fnc_prob_deeper as f

def test_1():
    model = f.NetDeeper()
    assert model.conv1.out_channels==8, 'The hyper-parameters in Conv1 are incorrect'

def test_2():
    model = f.NetDeeper()
    assert model.conv2.in_channels==8, 'The hyper-parameters in Conv2 are incorrect'
    assert model.conv2.out_channels==8, 'The hyper-parameters in Conv2 are incorrect'

def test_3():
    model = f.NetDeeper()
    assert model.fc1.in_features==8*6*6, 'The hyper-parameters in fc1 are incorrect'
    assert model.fc1.out_features==16, 'The hyper-parameters in fc1 are incorrect'

def test_4():
    model = f.NetDeeper()
    assert model.fc2.in_features==16, 'The hyper-parameters in fc2 are incorrect'
    assert model.fc2.out_features==16, 'The hyper-parameters in fc2 are incorrect'

def test_5():
    model = f.NetDeeper()
    assert model.fc3.in_features==16, 'The hyper-parameters in fc3 are incorrect'
    assert model.fc3.out_features==10, 'The hyper-parameters in fc3 are incorrect'
    
if __name__ == "__main__":
    test_1()
    test_2()
    test_3()
    test_4()
    test_5()
