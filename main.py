import PredictiveCoding2D as pc

while True:
    print('\nWelcome to the Predictive Coding Program')
    print('1. Predictive Coding Compression\n2. Predictive Coding Decompression\n3. Quit')
    choice = input('Enter your choice: ')

    if choice == '1':
        pc.compress()

    elif choice == '2':
        pc.decompress()

    elif choice == '3':
        print('Thank you for using this program')
        break

    else:
        print('Invalid choice')