import fnc_prob_parameters as f

val1 = 4
val2 = 3*3*4*3
val3 = 3*3*10*3 + 10

def test_question1():
    assert f.question1()==val1, 'The number of parameters for the bias is incorrect'

def test_question2():
    assert f.question2()==val2, 'The number of parameters for the kernel weights is incorrect'

def test_question3():
    assert f.question3()==val3, 'The total number of parameters is incorrect'

if __name__ == "__main__":
    test_question1()
    test_question2()
    test_question3()