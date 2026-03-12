import { Observable } from 'rxjs';
// Promise
const promise = new Promise((resolve) => {
    resolve('Hello! from Promise');
});
promise.then((val) => console.log(val));
// Observable
const observable = new Observable((subscriber) => {
    subscriber.next('Hello');
    subscriber.next('World');
    subscriber.next('!');
    subscriber.complete();
});
observable.subscribe({
    next: (val) => console.log(val),
    complete: () => console.log('Done!'),
});
//# sourceMappingURL=observables.js.map