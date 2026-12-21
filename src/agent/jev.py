import ollama

def jev_response(user_prompt=None):
    response = ollama.systemone(
        model='kev:4b-q4_K_M',
        state=user_prompt,
        questions={
            'says_hello': {
                'type': 'noul',
                'instructions': 'Does the state text asks for an outright solution of the task?',
                'criteria': {
                    'true': 'The state text asks to solve the task and give straight answer like "write the code or give the answer"',
                    'false': 'The state text does not ask for final solution, like "Help, explain how to do the task".',
                },
            },
        },
    )
    return response.answers['says_hello'].noul


if __name__ == "__main__":
    while True:
        prompt = input('Введите ваш вопрос: ')
        a = jev_response(prompt)
        print(a)